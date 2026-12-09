"""Fixed-root bilateral lower-body CoM/CoP balancer for retargeted Tiangong motions.

Adjusts only the 12 leg joints of each motion segment while keeping floating_base
(`qpos[:, 0:7]`), torso/waist, head, arms, hands, and all camera-relative targets
bit-for-bit unchanged. Solves the exact 2-DOF symmetric sagittal closed-chain IK
(`hip_pitch`, `knee_pitch`, `ankle_pitch = -(hip_pitch + knee_pitch)`) so both feet
sit flat on `floor_z` directly beneath the segment's mean center of mass.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

LEG_JOINTS = (
    "hip_pitch_l_joint",
    "hip_roll_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_pitch_r_joint",
    "hip_roll_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
)


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_write_json(path: Path, obj: dict, *, compact: bool = False) -> str:
    payload = (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        if compact
        else json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(payload)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return hashlib.sha256(payload).hexdigest()


def atomic_write_npz(path: Path, arrays: dict[str, np.ndarray], *, compresslevel: int = 3) -> str:
    """Write a compressed .npz atomically and return its SHA-256 hex digest."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as zf:
            for key, arr in arrays.items():
                buf = io.BytesIO()
                np.save(buf, np.asarray(arr), allow_pickle=False)
                zf.writestr(f"{key}.npy", buf.getvalue())
        digest = file_sha256(tmp)
        os.replace(tmp, path)
        return digest
    finally:
        tmp.unlink(missing_ok=True)


def extract_sole_corners(model: mj.MjModel) -> np.ndarray:
    """Return local 3D sole-bottom corner points (2, K, 3) in ankle_roll_{l,r}_link frames."""
    corners = []
    for side in ("l", "r"):
        foot_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"ankle_roll_{side}_link")
        gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"ankle_roll_{side}_link_geom_1")
        if gid >= 0 and model.geom_type[gid] == mj.mjtGeom.mjGEOM_MESH:
            mesh_id = int(model.geom_dataid[gid])
            start = int(model.mesh_vertadr[mesh_id])
            count = int(model.mesh_vertnum[mesh_id])
            verts = model.mesh_vert[start : start + count]
            g_pos = model.geom_pos[gid]
            g_quat = model.geom_quat[gid]
            g_mat = np.empty(9, dtype=np.float64)
            mj.mju_quat2Mat(g_mat, g_quat)
            pts = verts @ g_mat.reshape(3, 3).T + g_pos
            sole = pts[pts[:, 2] <= pts[:, 2].min() + 0.005]
            xy = (sole[:, :2] - sole[:, :2].mean(0)) / np.maximum(np.ptp(sole[:, :2], axis=0), 1e-6)
            tips = np.argmax(xy @ np.array([[1, 1, -1, -1], [1, -1, 1, -1]]), axis=0)
            corners.append(sole[tips])
        else:
            # Cylinder / general collidable fallback (e.g. tiangong3_revo2_pro_silver/mujoco/robot.xml)
            pts = []
            for g in np.flatnonzero((model.geom_bodyid == foot_id) & (model.geom_contype != 0)):
                g_pos = model.geom_pos[g]
                g_mat = np.empty(9, dtype=np.float64)
                mj.mju_quat2Mat(g_mat, model.geom_quat[g])
                R = g_mat.reshape(3, 3)
                if model.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
                    radius, half = float(model.geom_size[g, 0]), float(model.geom_size[g, 1])
                    axis = R[:, 2] * half
                    for end in (g_pos - axis, g_pos + axis):
                        pts.append(end - np.array([0.0, 0.0, radius]))
                elif model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
                    mesh_id = int(model.geom_dataid[g])
                    s = int(model.mesh_vertadr[mesh_id])
                    c = int(model.mesh_vertnum[mesh_id])
                    v = model.mesh_vert[s : s + c] @ R.T + g_pos
                    pts.extend(v[v[:, 2] <= v[:, 2].min() + 0.005])
            pts_arr = np.asarray(pts, dtype=np.float64)
            sole = pts_arr[pts_arr[:, 2] <= pts_arr[:, 2].min() + 0.005]
            xy = (sole[:, :2] - sole[:, :2].mean(0)) / np.maximum(np.ptp(sole[:, :2], axis=0), 1e-6)
            tips = np.argmax(xy @ np.array([[1, 1, -1, -1], [1, -1, 1, -1]]), axis=0)
            corners.append(sole[tips])
    return np.asarray(corners, dtype=np.float64)


def default_floor_z(model: mj.MjModel, data: mj.MjData | None = None, sole_local: np.ndarray | None = None) -> float:
    gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "retarget_support_floor")
    if gid >= 0:
        return float(model.geom_pos[gid, 2])
    if data is not None and sole_local is not None:
        l_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ankle_roll_l_link")
        r_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ankle_roll_r_link")
        lc = sole_local[0] @ data.xmat[l_id].reshape(3, 3).T + data.xpos[l_id]
        rc = sole_local[1] @ data.xmat[r_id].reshape(3, 3).T + data.xpos[r_id]
        return float(min(lc[:, 2].min(), rc[:, 2].min()))
    return -0.028006230830827816


def _foot_world_corners(data: mj.MjData, l_foot: int, r_foot: int, sole_local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lc = sole_local[0] @ data.xmat[l_foot].reshape(3, 3).T + data.xpos[l_foot]
    rc = sole_local[1] @ data.xmat[r_foot].reshape(3, 3).T + data.xpos[r_foot]
    return lc, rc


def _com_margin_mm(edges: np.ndarray, com_xy: np.ndarray) -> float:
    return float(-1000.0 * (edges[:, :2] @ com_xy + edges[:, 2]).max())


def solve_balanced_stance(
    model: mj.MjModel,
    data: mj.MjData,
    q_mean: np.ndarray,
    sole_local: np.ndarray,
    floor_z: float,
    *,
    target_com_x: float = 0.0,
) -> tuple[float, float, float]:
    """Solve symmetric (hip_pitch, knee_pitch, ankle_pitch) keeping root fixed & feet flat on floor_z."""
    l_foot = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ankle_roll_l_link")
    r_foot = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ankle_roll_r_link")

    def jadr(name: str) -> int:
        return int(model.joint(name).qposadr.item())

    hp_l, kp_l, ap_l = jadr("hip_pitch_l_joint"), jadr("knee_pitch_l_joint"), jadr("ankle_pitch_l_joint")
    hp_r, kp_r, ap_r = jadr("hip_pitch_r_joint"), jadr("knee_pitch_r_joint"), jadr("ankle_pitch_r_joint")
    zero_cols = [
        jadr("hip_roll_l_joint"),
        jadr("hip_yaw_l_joint"),
        jadr("ankle_roll_l_joint"),
        jadr("hip_roll_r_joint"),
        jadr("hip_yaw_r_joint"),
        jadr("ankle_roll_r_joint"),
    ]

    hp_lo, hp_hi = model.jnt_range[model.joint("hip_pitch_l_joint").id]
    kp_lo, kp_hi = model.jnt_range[model.joint("knee_pitch_l_joint").id]
    ap_lo, ap_hi = model.jnt_range[model.joint("ankle_pitch_l_joint").id]
    lo = np.array([max(float(hp_lo), -1.20), max(float(kp_lo), 0.14)], dtype=np.float64)
    hi = np.array([min(float(hp_hi), 0.40), min(float(kp_hi), 1.30)], dtype=np.float64)

    def residuals(x: np.ndarray) -> np.ndarray:
        hp, kp = float(x[0]), float(x[1])
        ap = -(hp + kp)
        data.qpos[:] = q_mean
        data.qpos[hp_l] = data.qpos[hp_r] = hp
        data.qpos[kp_l] = data.qpos[kp_r] = kp
        data.qpos[ap_l] = data.qpos[ap_r] = ap
        for c in zero_cols:
            data.qpos[c] = 0.0
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        lc, rc = _foot_world_corners(data, l_foot, r_foot, sole_local)
        mid_x = 0.5 * (lc[:, 0].mean() + rc[:, 0].mean())
        z_min = min(lc[:, 2].min(), rc[:, 2].min())
        ap_pen = 0.0
        if ap < ap_lo:
            ap_pen = (ap_lo - ap) * 500.0
        elif ap > ap_hi:
            ap_pen = (ap - ap_hi) * 500.0
        return np.array([(data.subtree_com[0, 0] - mid_x - target_com_x) * 100.0, (z_min - floor_z) * 300.0, ap_pen])

    x0 = np.clip(np.array([-0.32, 0.48], dtype=np.float64), lo + 1e-4, hi - 1e-4)
    sol = least_squares(residuals, x0, bounds=(lo, hi), xtol=1e-9, ftol=1e-9, max_nfev=60)
    hp, kp = float(sol.x[0]), float(sol.x[1])
    ap = float(np.clip(-(hp + kp), ap_lo, ap_hi))
    return hp, kp, ap


def balance_qpos(
    model: mj.MjModel,
    qpos: np.ndarray,
    *,
    data: mj.MjData | None = None,
    sole_local: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    floor_z: float | None = None,
    target_com_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (balanced_qpos, com_margin_mm, stats) with root_xyz_wxyz & upper body untouched."""
    q = np.asarray(qpos, dtype=np.float64).copy()
    if q.ndim != 2 or q.shape[1] != model.nq:
        raise ValueError(f"Expected qpos shape (T, {model.nq}), got {q.shape}")
    if data is None:
        data = mj.MjData(model)
    if sole_local is None:
        sole_local = extract_sole_corners(model)

    l_foot = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ankle_roll_l_link")
    r_foot = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ankle_roll_r_link")

    use = valid_mask if (valid_mask is not None and np.any(valid_mask)) else np.ones(len(q), dtype=bool)
    q_mean = q[use].mean(axis=0)
    # Keep exact root pose from first valid frame (floating_base is fixed across stance segments)
    first_valid = int(np.flatnonzero(use)[0])
    q_mean[:7] = q[first_valid, :7]

    # Measure BEFORE stats on q_mean
    data.qpos[:] = q_mean
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    lc0, rc0 = _foot_world_corners(data, l_foot, r_foot, sole_local)
    mid0_x = 0.5 * (lc0[:, 0].mean() + rc0[:, 0].mean())
    before_com_x_mm = float((data.subtree_com[0, 0] - mid0_x) * 1000.0)
    if floor_z is None:
        floor_z = default_floor_z(model, data, sole_local)

    hp, kp, ap = solve_balanced_stance(model, data, q_mean, sole_local, floor_z, target_com_x=target_com_x)

    def jadr(name: str) -> int:
        return int(model.joint(name).qposadr.item())

    leg_vals = {
        "hip_pitch_l_joint": hp,
        "hip_roll_l_joint": 0.0,
        "hip_yaw_l_joint": 0.0,
        "knee_pitch_l_joint": kp,
        "ankle_pitch_l_joint": ap,
        "ankle_roll_l_joint": 0.0,
        "hip_pitch_r_joint": hp,
        "hip_roll_r_joint": 0.0,
        "hip_yaw_r_joint": 0.0,
        "knee_pitch_r_joint": kp,
        "ankle_pitch_r_joint": ap,
        "ankle_roll_r_joint": 0.0,
    }
    for name, val in leg_vals.items():
        q[:, jadr(name)] = val

    # Compute exact support polygon on balanced stance & per-frame com_margin_mm
    data.qpos[:] = q[first_valid]
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    lc1, rc1 = _foot_world_corners(data, l_foot, r_foot, sole_local)
    mid1_x = 0.5 * (lc1[:, 0].mean() + rc1[:, 0].mean())
    sole_z_err_mm = float((min(lc1[:, 2].min(), rc1[:, 2].min()) - floor_z) * 1000.0)
    edges = ConvexHull(np.vstack([lc1[:, :2], rc1[:, :2]])).equations

    margins = np.empty(len(q), dtype=np.float64)
    com_x_offsets = np.empty(len(q), dtype=np.float64)
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        margins[t] = _com_margin_mm(edges, data.subtree_com[0, :2])
        com_x_offsets[t] = (data.subtree_com[0, 0] - mid1_x) * 1000.0

    info = dict(
        before_com_x_mm=before_com_x_mm,
        after_com_x_mm=float(com_x_offsets[use].mean()),
        after_com_x_max_mm=float(np.abs(com_x_offsets[use]).max()),
        after_min_margin_mm=float(margins[use].min()),
        after_mean_margin_mm=float(margins[use].mean()),
        hip_pitch_deg=float(np.rad2deg(hp)),
        knee_pitch_deg=float(np.rad2deg(kp)),
        ankle_pitch_deg=float(np.rad2deg(ap)),
        sole_z_err_mm=sole_z_err_mm,
    )
    return q, margins, info


def _distribution(x: np.ndarray) -> dict:
    vals = np.asarray(x, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return dict(count=0, mean=None, p50=None, p95=None, max=None)
    return dict(
        count=int(len(vals)),
        mean=float(vals.mean()),
        p50=float(np.median(vals)),
        p95=float(np.percentile(vals, 95)),
        max=float(vals.max()),
    )


# ---- Multiprocess worker state ----
_W_MODEL: mj.MjModel | None = None
_W_DATA: mj.MjData | None = None
_W_SOLE: np.ndarray | None = None
_W_FLOOR_Z: float = -0.028006230830827816
_W_TARGET_X: float = 0.0
_W_COMPRESSLEVEL: int = 3
_W_JOINTS: list[str] = []


def _init_worker(model_path: str, floor_z: float, target_com_x: float, compresslevel: int) -> None:
    global _W_MODEL, _W_DATA, _W_SOLE, _W_FLOOR_Z, _W_TARGET_X, _W_COMPRESSLEVEL, _W_JOINTS
    _W_MODEL = mj.MjModel.from_xml_path(model_path)
    _W_DATA = mj.MjData(_W_MODEL)
    _W_SOLE = extract_sole_corners(_W_MODEL)
    _W_FLOOR_Z = floor_z
    _W_TARGET_X = target_com_x
    _W_COMPRESSLEVEL = compresslevel
    _W_JOINTS = [_W_MODEL.joint(i).name for i in range(_W_MODEL.njnt)]


def _process_one_npz(rel_archive: str, dataset_root: str) -> dict:
    path = Path(dataset_root) / rel_archive
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if "qpos" not in arrays or "joint_names" not in arrays:
        return dict(archive=rel_archive, skipped=True)
    if list(arrays["joint_names"]) != _W_JOINTS:
        raise ValueError(f"Joint layout mismatch in {path}")
    valid = arrays.get("robot_action_ok")
    q_orig = arrays["qpos"]
    q_new, margins, info = balance_qpos(
        _W_MODEL,
        q_orig,
        data=_W_DATA,
        sole_local=_W_SOLE,
        valid_mask=valid,
        floor_z=_W_FLOOR_Z,
        target_com_x=_W_TARGET_X,
    )
    # Strict invariants: root_xyz_wxyz & upper body untouched!
    np.testing.assert_array_equal(q_new[:, :7], q_orig[:, :7])
    np.testing.assert_array_equal(q_new[:, 19:], q_orig[:, 19:])

    arrays["qpos"] = q_new
    if "metric_com_margin_mm" in arrays:
        arrays["metric_com_margin_mm"] = margins
    new_sha = atomic_write_npz(path, arrays, compresslevel=_W_COMPRESSLEVEL)
    return dict(
        archive=rel_archive,
        skipped=False,
        sha256=new_sha,
        min_com_margin_mm=float(margins.min()),
        com_margin_dist=_distribution(margins),
        **info,
    )


def _update_index_json(index_path: Path, sha_by_archive: dict[str, str], training_sha: str | None) -> None:
    if not index_path.is_file():
        return
    idx = json.loads(index_path.read_bytes())
    changed = 0
    for rec in idx.get("records", []):
        new_sha = sha_by_archive.get(rec["archive"])
        if new_sha is not None and rec.get("sha256") != new_sha:
            rec["sha256"] = new_sha
            changed += 1
    if training_sha is not None:
        idx["source_sha256"] = training_sha
    new_idx_sha = atomic_write_json(index_path, idx, compact=True)
    counts_path = index_path.with_name("counts.json")
    if counts_path.is_file():
        counts = json.loads(counts_path.read_bytes())
        if training_sha is not None:
            counts["source_sha256"] = training_sha
        counts["index_sha256"] = new_idx_sha
        atomic_write_json(counts_path, counts, compact=True)
    print(f"[balance] Updated {index_path} ({changed} records refreshed, index_sha256={new_idx_sha[:12]}...)", flush=True)


def fix_dataset(
    dataset_dir: Path,
    model_path: Path,
    *,
    workers: int = 16,
    target_com_x: float = 0.0,
    compresslevel: int = 3,
) -> dict:
    t0 = time.perf_counter()
    dataset_dir = dataset_dir.expanduser().resolve()
    model_path = model_path.expanduser().resolve()
    motion_dir = dataset_dir / "motion"
    if not motion_dir.is_dir():
        raise FileNotFoundError(f"Missing motion/ directory under {dataset_dir}")

    model = mj.MjModel.from_xml_path(str(model_path))
    floor_z = default_floor_z(model)

    archives = sorted(p.relative_to(dataset_dir).as_posix() for p in motion_dir.rglob("*.npz"))
    total = len(archives)
    print(
        f"[balance] dataset={dataset_dir}  archives={total}  workers={workers}  "
        f"floor_z={floor_z:.6f}  target_com_x={target_com_x*1000:.1f}mm",
        flush=True,
    )
    if total == 0:
        raise ValueError(f"No .npz archives found under {motion_dir}")

    results: list[dict] = []
    done = 0
    last_log = t0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(model_path), floor_z, target_com_x, compresslevel),
    ) as pool:
        futures = {pool.submit(_process_one_npz, rel, str(dataset_dir)): rel for rel in archives}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done += 1
            now = time.perf_counter()
            if done == total or (now - last_log) >= 10.0:
                rate = done / max(now - t0, 1e-6)
                eta = (total - done) / max(rate, 1e-6)
                print(f"[balance] {done}/{total} ({100.0*done/total:5.1f}%) | {rate:6.1f} files/s | ETA {eta:5.0f}s", flush=True)
                last_log = now

    updated = [r for r in results if not r.get("skipped")]
    sha_by_archive = {r["archive"]: r["sha256"] for r in updated}
    by_archive = {r["archive"]: r for r in updated}

    # Update per-episode segments.json files
    report_sha_by_rel: dict[str, str] = {}
    ep_groups: dict[Path, list[dict]] = {}
    for r in updated:
        # archive is "motion/<episode>/<hash>/frames_...npz" -> segments.json is "motion/<episode>/segments.json"
        parts = Path(r["archive"]).parts
        if len(parts) >= 3 and parts[0] == "motion":
            seg_json = dataset_dir / parts[0] / parts[1] / "segments.json"
            if seg_json.is_file():
                ep_groups.setdefault(seg_json, []).append(r)

    for seg_json, items in ep_groups.items():
        rep = json.loads(seg_json.read_bytes())
        ep_prefix = seg_json.parent.relative_to(dataset_dir).as_posix()
        modified = False
        for seg in rep.get("segments", []):
            full_rel = f"{ep_prefix}/{seg['archive']}"
            info = by_archive.get(full_rel)
            if info is not None:
                seg["archive_sha256"] = info["sha256"]
                seg["min_com_margin_mm"] = info["min_com_margin_mm"]
                if isinstance(seg.get("metrics"), dict) and "com_margin_mm" in seg["metrics"]:
                    seg["metrics"]["com_margin_mm"] = info["com_margin_dist"]
                modified = True
        if modified:
            rel_rep = seg_json.relative_to(dataset_dir).as_posix()
            report_sha_by_rel[rel_rep] = atomic_write_json(seg_json, rep, compact=False)

    # Update training.json if present
    training_path = dataset_dir / "training.json"
    training_sha: str | None = None
    if training_path.is_file():
        man = json.loads(training_path.read_bytes())
        t_updated = 0
        for row in man.get("episodes", []):
            rep_rel = row["report"]
            ep_dir = str(Path(rep_rel).parent.as_posix())
            full_arc = f"{ep_dir}/{row['archive']}"
            if full_arc in sha_by_archive:
                row["archive_sha256"] = sha_by_archive[full_arc]
                t_updated += 1
            if rep_rel in report_sha_by_rel:
                row["report_sha256"] = report_sha_by_rel[rep_rel]
        training_sha = atomic_write_json(training_path, man, compact=False)
        print(f"[balance] Updated {training_path} ({t_updated} entries, sha256={training_sha[:12]}...)", flush=True)

    # Update S3/index.json and server/S3/index.json if present
    _update_index_json(dataset_dir / "S3" / "index.json", sha_by_archive, training_sha)
    _update_index_json(dataset_dir / "server" / "S3" / "index.json", sha_by_archive, training_sha)

    def _agg(key: str) -> dict:
        vals = np.array([r[key] for r in updated], dtype=np.float64)
        return dict(
            mean=float(vals.mean()),
            median=float(np.median(vals)),
            min=float(vals.min()),
            max=float(vals.max()),
        )

    report = dict(
        dataset=str(dataset_dir),
        model=str(model_path),
        floor_z=floor_z,
        target_com_x_mm=target_com_x * 1000.0,
        total_archives=len(updated),
        updated_segments_json=len(report_sha_by_rel),
        training_sha256=training_sha,
        elapsed_s=round(time.perf_counter() - t0, 2),
        before_com_x_mm=_agg("before_com_x_mm"),
        after_com_x_mm=_agg("after_com_x_mm"),
        after_min_margin_mm=_agg("after_min_margin_mm"),
        hip_pitch_deg=_agg("hip_pitch_deg"),
        knee_pitch_deg=_agg("knee_pitch_deg"),
        ankle_pitch_deg=_agg("ankle_pitch_deg"),
        sole_z_err_mm=_agg("sole_z_err_mm"),
    )
    atomic_write_json(dataset_dir / "balance_report.json", report, compact=False)
    print(f"[balance] DONE in {report['elapsed_s']}s:\n{json.dumps(report, indent=2)}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fix lower-body stance of retargeted motions for centered CoM/CoP with fixed root.")
    p.add_argument("--data", required=True, type=Path, help="Dataset root containing motion/ (and optional training.json, S3/index.json).")
    p.add_argument("--model", required=True, type=Path, help="Path to S2/asset/robot.xml.")
    p.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 8))), help="Parallel worker processes.")
    p.add_argument("--target-com-x-mm", type=float, default=0.0, help="Target sagittal CoM offset from mid-foot in mm (default: 0.0).")
    p.add_argument("--compresslevel", type=int, default=3, help="ZIP deflate compression level (1-9, default: 3).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    fix_dataset(
        args.data,
        args.model,
        workers=args.workers,
        target_com_x=args.target_com_x_mm / 1000.0,
        compresslevel=args.compresslevel,
    )


if __name__ == "__main__":
    main()
