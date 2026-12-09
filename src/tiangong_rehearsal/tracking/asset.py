"""Build the floating DEX body with the exact camera and Revo2 chains used by retarget."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from .. import paths

RUNS = paths.DATA / "tracking"
CORPUS = os.environ.get("TIANGONG_TRACKING_CORPUS")
DATA = Path(CORPUS).expanduser().resolve() if CORPUS else paths.DATA / "m2/human1m_100h"
ASSET = RUNS / "S2/asset"
BODY = paths.DEX_BODY / "dex_hands.xml"
IDS = paths.DEX_BODY / "dex_identified.json"
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HEAD = ["head_yaw_joint", "head_pitch_joint"]
HAND = [f"{s}_{part}_joint" for s in SIDES for part in
        ["thumb_metacarpal", *(f"{f}_proximal" for f in FINGERS)]]
TIPS = [f"{s}_{f}_tip" for s in SIDES for f in FINGERS[:2]]
TORSO = {"pelvis", "waist_pitch_link", "waist_roll_link", "waist_yaw_link"}


def region(body):
    if body in TORSO:
        return "torso"
    if body.startswith(("elbow_", "wrist_", "left_", "right_")):
        return "arm_hand"
    return "other"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convex_mesh(source, dest):
    # Preserve the full convex collision surface. Newton and MuJoCo collide convex meshes.
    if source.suffix.lower() == ".obj":
        with source.open() as stream:
            points = [line.split()[1:4] for line in stream if line.startswith("v ")]
        points = np.asarray(points, dtype=np.float64)
    else:
        import trimesh
        points = np.asarray(trimesh.load_mesh(source, process=False).vertices)
    points = np.unique(points, axis=0)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    tri = points[faces]
    inward = (np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]) *
              hull.equations[:, :3]).sum(1) < 0
    faces[inward] = faces[inward, ::-1]
    vertices, indices = np.unique(faces.reshape(-1), return_inverse=True)
    with dest.open("w") as stream:
        np.savetxt(stream, points[vertices], fmt="v %.12g %.12g %.12g")
        np.savetxt(stream, indices.reshape(-1, 3) + 1, fmt="f %d %d %d")


def build(ref, out):
    out.mkdir(parents=True, exist_ok=True)
    meshes = out / "meshes"
    meshes.mkdir(exist_ok=True)
    base = ET.parse(BODY).getroot()
    human = ET.parse(ref).getroot()
    directories = [(doc, (file.parent / doc.find("compiler").get("meshdir")).resolve())
                   for doc, file in ((base, BODY), (human, ref))]
    silver_dir = directories[1][1].parent
    urdf = silver_dir / "urdf/tiangong3_revo2_pro_silver.urdf"
    limits = {j.get("name"): j.find("limit") for j in ET.parse(urdf).iter("joint")}
    assets = {mesh.get("name"): (folder / mesh.get("file"), mesh)
              for doc, folder in directories for mesh in doc.findall("asset/mesh")}
    body = lambda tree, name: tree.find(f".//body[@name='{name}']")
    pelvis = body(base, "pelvis")
    pelvis.set("pos", body(human, "pelvis").get("pos"))
    pelvis.find("freejoint").set("name", "floating_base")
    for name in HEAD:
        joint = human.find(f".//joint[@name='{name}']")
        body(base, name.replace("_joint", "_link")).append(joint)
    for side in ("l", "r"):
        wrist = f"wrist_roll_{side}_link"
        for child in body(base, wrist).findall("body"):
            body(base, wrist).remove(child)
        body(base, wrist).extend(body(human, wrist).findall("body"))
    base.append(human.find("equality"))
    base.set("model", "tiangong_floating_revo2")
    base.find("compiler").set("meshdir", "meshes")
    base.find("asset").clear()
    sources = {}
    for b in base.iter("body"):
        label = b.get("name")
        for i, geom in enumerate(b.findall("geom")):
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                b.remove(geom)
                continue
            kind = region(label)
            ct, ca = {"arm_hand": (4, 3), "torso": (2, 5), "other": (8, 1)}[kind]
            geom.set("name", f"{label}_geom_{i}")
            geom.set("contype", str(ct))
            geom.set("conaffinity", str(ca))
            name = geom.get("mesh")
            if name and name not in sources:
                source, attrib = assets[name]
                filename = f"{name}.obj"
                convex_mesh(source, meshes / filename)
                m = ET.SubElement(base.find("asset"), "mesh", name=name, file=filename)
                for key in ("scale", "refpos", "refquat"):
                    if key in attrib.attrib:
                        m.set(key, attrib.get(key))
                sources[name] = sha(source)
    identified = json.loads(IDS.read_bytes())
    parameters = identified["parameters"]
    names = identified["joint_order"] + HEAD + HAND
    actuators = ET.SubElement(base, "actuator")
    for name in names:
        joint = base.find(f".//joint[@name='{name}']")
        if name not in parameters:
            limit = limits[name]
            neck = name in HEAD
            parameters[name] = dict(stiffness=20.0 if neck else 8.0, damping=1.0 if neck else .15,
                                    armature=float(joint.get("armature", "0")) if neck else .001,
                                    friction=0., viscous_friction=float(joint.get("damping", "0")),
                                    effort_limit_sim=float(limit.get("effort")),
                                    velocity_limit_sim=float(limit.get("velocity")))
        p = parameters[name]
        effort = p["effort_limit_sim"]
        joint.set("armature", str(p["armature"]))
        joint.set("frictionloss", str(p["friction"]))
        joint.set("damping", str(p["viscous_friction"]))
        joint.set("actuatorfrcrange", f"{-effort} {effort}")
        ET.SubElement(actuators, "position", name=name, joint=name, kp=str(p["stiffness"]),
                      kv=str(p["damping"]), forcerange=f"{-effort} {effort}", ctrlrange=joint.get("range"))
    followers = {}
    for e in base.findall("equality/joint"):
        distal = e.get("joint1")
        joint = base.find(f".//joint[@name='{distal}']")
        joint.set("armature", ".001")
        parent, coef = e.get("joint2"), list(map(float, e.get("polycoef").split()))
        if coef[0] != 0 or any(coef[2:]):
            raise ValueError(f"Nonlinear coupling needs explicit handling: {distal}")
        followers[distal] = [parent, coef[1]]
    floor = human.find("./worldbody/geom[@name='retarget_support_floor']")
    floor.set("contype", "1")
    floor.set("conaffinity", "14")
    base.find("worldbody").insert(0, floor)
    ET.SubElement(base, "option", timestep="0.005", integrator="implicitfast", cone="pyramidal")
    ET.indent(base)
    xml = out / "robot.xml"
    ET.ElementTree(base).write(xml, encoding="utf-8", xml_declaration=True)
    meta = dict(drives=names, parameters=parameters, followers=followers, floor_z=float(floor.get("pos").split()[2]),
                body_sha256=sha(BODY), retarget_xml_sha256=sha(ref), urdf_sha256=sha(urdf),
                identified_sha256=sha(IDS), mesh_source_sha256=sources, xml_sha256=sha(xml),
                new_axis_gain_source="tg_harness robot_collection/scripts/run_collection.py:98-100 (simulation prior)",
                new_axis_velocity_effort_source=urdf.name, neck_hand_delay="0 substeps nominal; hardware unmeasured",
                ground="One ground plane inside each isolated world at the retarget height")
    (out / "asset.json").write_text(json.dumps(meta, indent=2)+"\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, default=ASSET)
    args = parser.parse_args()
    if args.reference is None:
        row = next(r for r in json.loads((DATA/"training.json").read_bytes())["episodes"] if r["split"] == "eval")
        path = (DATA/row["report"]).parent / row["archive"]
        if sha(path) != row["archive_sha256"]:
            raise ValueError("Reference checksum mismatch")
        args.reference = path.parent / "robot_head.xml"
        with np.load(path) as archive:
            if sha(args.reference) != str(archive["model_xml_sha256"]):
                raise ValueError("Model checksum mismatch")
    m = build(args.reference, args.output)
    print(args.output, len(m["drives"]), len(m["followers"]), m["xml_sha256"])
