# Tiangong WAM & Unified SONIC Implementation Specification (v1.0)

> **Audience & Purpose**: Self-contained architectural and engineering specification for implementing the **Tiangong World-Action Model (`S1`)** and **Unified Multi-Modal SONIC Executor (`S0`)** in `tiangong-rehearsal`. Designed so an implementation agent or engineer can execute Phases 1–5 end-to-end without ambiguity, hidden assumptions, or architectural drift.

---

## 0. Mandatory Prerequisites & Codebase Anchors

### 0.1 Git Branch & Checkpoint Provenance
1. **Required Base Branch**: Implementation **must** start from (or merge) `origin/feature/head-hand-curriculum` (commit `c5abe68`, currently checked out in sibling worktree `/home/eai/Documents/code/tiangong-rehearsal-hh`), because `BodySonic(head_hand_conditioning=True)` and `HeadHandTokenizer` live on that branch. Do **not** overwrite uncommitted probe files in `/home/eai/Documents/code/tiangong-rehearsal` without creating a clean feature branch (e.g. `feature/tiangong-wam-v1` branched from `origin/feature/head-hand-curriculum`).
2. **Anchor SONIC S0 Body Checkpoint**:
   - Server (`Hi-CVPR-lab2`): `/root/workspace/runs/tiangong-hh/body_v5_scratch_20261207_183333_e11776/final.pt`
   - Local mirror: `/home/eai/Documents/code/tiangong-rehearsal-hh/runs/tracking/body_v5_scratch_20261207_183333_e11776/final.pt` (20,000 iterations, `task_preset="body_v5"`).
3. **Anchor Neck + Revo2 Hand Tokenizer Checkpoint**:
   - Relative path: `data/tracking/head_hand/tokenizer_v1/head_hand.pt`
   - Verified SHA-256: `2cf6019fee17d3c6d23c8de90152a996d9314beac230581d99f001be8bc780be`
4. **Production foundation weights**. The three training stages inherit `configs/wam/base_groot2.yaml`, which pins the Hugging Face revisions for the Cosmos-Predict2.5-2B base/pre-trained EMA, Wan2.1 VAE and frozen Cosmos-Reason1-7B. The legacy `base_turbo.yaml` recipe pairs the adapted Wan2.1-1.3B backbone with Wan2.2 and Reason2.
5. **Reusable Existing Modules (Do NOT Duplicate)**:
   - `src/tiangong_rehearsal/tracking/models/sonic.py` (`BodySonic`, `TokenPolicy`, `FSQ_LEVELS=32`, `_BodyFSQ`, `body_features`)
   - `src/tiangong_rehearsal/tracking/models/head_hand.py` (`HeadHandTokenizer`, `load_tokenizer`)
   - `src/tiangong_rehearsal/tracking/tasks/state.py` (`proprio`, `proprio_dim`, `BODY_PROPRIO=93`)
   - `src/tiangong_rehearsal/tracking/tasks/kinematics.py` & `tiangong.py` (43-drive order, differentiable FK, servo limits)
   - `src/tiangong_rehearsal/wam/annotations.py` (T1 episode summary + T2 half-open subtask intervals `[start_s, end_s)` & `boundary_frame`)
   - `src/tiangong_rehearsal/wam/reference.py` (`control_joints()`, 43-drive ordering contract)

### 0.2 Eight Non-Negotiable Engineering Principles
1. **Module Decoupling**: Strictly separate `configs`, `contracts`, `tokenizers`, `datasets`, `models`, `losses`, `trainer`, `inference`, `evaluation`, and `deployment`. Zero circular imports; no physics simulator (`newton`/`warp`) import inside `datasets`, `models`, or `trainer`.
2. **Config-Driven**: Every model dimension, loss weight, modality toggle, data mixture, and schedule lives in typed `dataclass` configs loaded via `yaml.safe_load` with explicit `base_config` inheritance and `--set key.subkey=val` CLI overrides. Zero `if exp == "v2":` branches; zero `!!python/object` YAML tags.
3. **Simplicity (KISS / DRY / YAGNI)**: No custom registry metaclass magic, no deep inheritance trees, no speculative wrappers. A plain `build_<component>(cfg)` factory function per subpackage is sufficient.
4. **Unified Interfaces**: Train, offline evaluation, Newton closed-loop evaluation, and real-robot deployment must call the exact same `WAMModel`, `WAMDenoiser`, and `SonicBridge` code paths.
5. **Training Reliability**: Support single-GPU and multi-GPU `torchrun` (`PyTorch FSDP2` and `DDP`), `bf16` mixed precision with explicit `fp32` guards on `SO(3)` / `atanh` / `acos` / `FSQ`, gradient accumulation, EMA weights, atomic checkpoint writes (`.tmp` + `os.replace`), exact resume (model, EMA, optimizer, scheduler, per-rank RNG states, DataLoader step/epoch cursor), deterministic validation set, and W&B logging.
6. **Strict Data Contracts**: Enforce explicit tensor shape, dtype, coordinate frame, physical units, `int64` nanosecond timestamps, and pinned normalization statistics. Hard-fail on NaN/Inf, timestamp reversal, or future leakage.
7. **Train–Deploy Consistency**: Every WAM checkpoint directory must emit an immutable `deploy_contract.json` binding clock rates (`50 Hz`), horizon (`50` steps), 43-drive order, normalization stats SHA-256, `sonic_checkpoint_sha256`, and `head_hand_checkpoint_sha256`. Deployment servers must refuse to start on any mismatch.
8. **Strict Verification**: Zero silent fallbacks, zero caught-and-ignored exceptions, zero dummy outputs. Every phase ships with automated `pytest` unit, integration, and smoke tests.

---

## 1. Design Provenance: Original GR00T 2 / SONIC vs. Autonomous Design

### 1.1 Inherited from GR00T 2 Whitepaper (`gr00t2_whitepaper.pdf`)
- The GR00T 2 base visual encoder uses the frozen Wan 2.1 VAE. A 224 × 320 image yields a 16-channel 28 × 40 latent grid and 280 spatial tokens with 2 × 2 patches. The legacy Turbo grid has 70 tokens per latent frame.
- Frozen Cosmos-Reason1-7B encodes the task instruction for cross-attention. The Cosmos base checkpoint supplies its trained text projection. Text keys and values can be reused across replans.
- **Flow Matching Objective (Sec. F.1.1 Eq. 10, p.84)**: Noise-minus-data linear interpolation:
  $$\mathbf{x}_\sigma = (1 - \sigma)\mathbf{x}_0 + \sigma\boldsymbol{\epsilon}, \quad \mathbf{v}_{\text{target}} = \boldsymbol{\epsilon} - \mathbf{x}_0, \quad \sigma \in [0, 1], \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
  Euler step from $\sigma_k \to \sigma_{k+1}$ (`0` = clean data, `1` = pure noise): $\mathbf{x}_{\sigma_{k+1}} = \mathbf{x}_{\sigma_k} + (\sigma_{k+1} - \sigma_k)\mathbf{v}_\theta(\mathbf{x}_{\sigma_k}, \sigma_k)$.
- **Conditioning Latent Noise Augmentation (Sec. F.5 Eq. 20, p.94)**: During training, perturb clean observation video latents $\mathbf{C}$ via $\tilde{\mathbf{C}} = (1 - \sigma_c)\mathbf{C} + \sigma_c\boldsymbol{\epsilon}$ with $\sigma_c \in \{0.0, 0.0245, 0.0480, 0.0925\}$ sampled with probabilities `[0.2, 0.2, 0.4, 0.2]`.
- **Noisy-Prefix Real-Time Chunking / RTC (Sec. 4.6.2 p.23, Sec. I.2 p.115)**: For seamless asynchronous `S1 -> S0` replanning under inference latency $d$ ticks, prefix steps `0..d-1` of the action chunk are conditioned on the previously committed actions (perturbed by $\mathcal{N}(0, 0.1^2)$ during RTC fine-tuning with flow time $\sigma=0$ on prefix tokens, clean at inference).
- **Optimizer & Schedule Recipes (Sec. 4.7.1, E.5, G.2, K.4)**: `AdamW` ($\beta_1=0.9, \beta_2=0.95$, weight decay `0.01`), `BF16` mixed precision, Warmup-Stable-Decay (`WSD`) LR schedule (`lr = 5e-5` main training, `3e-5` post-training), random `95%` spatial crop resized to `224 x 320`.

### 1.2 Inherited from Tiangong SONIC `body_v5` & Upstream `gear_sonic`
- **`50 Hz` (`20 ms`) S0 Control Contract**: `BodySonic` runs at `50 Hz` (`4 x 5 ms` physics substeps), consuming a `64D` 32-level FSQ body token (`2 x 32`), `10 x 93D` body proprioception history, `40D` `HeadHandTokenizer` FSQ token, and `10 x 28D` neck/hand `(q, qd)` history (`1314D` total) to output `29D` body joint targets, paired with `14D` neck + Revo2 hand targets (`43` total drives).
- **Upstream Multi-Modal Bottleneck Alignment (`UniversalTokenModule`)**: Modality-specific encoders map heterogeneous motion inputs into the shared pre-FSQ bottleneck with `1.0 * L_align + 1.0 * L_cycle + 0.01 * L_recon`.

### 1.3 Autonomous Designs Specific to Tiangong-WAM
1. **True Causal Action-Conditioned Forward World Decoding (`Current Image + SONIC Action Trunk -> Future Pixel Image + Future Motion`)**:
   - *Difference from GR00T 2*: In vanilla GR00T 2 (`Fig. 46`), video tokens do **not** attend to action tokens (`video -> action`), so GR00T 2 cannot simulate how a chosen SONIC action trunk changes the future image.
   - *Our Design*: Streams inside `MultiStreamDiT` follow the causal dependency order:
     $$[\text{Obs Video } \mathbf{V}_{\le t},\; \text{Proprio } \mathbf{s}_t] \longrightarrow [\text{Keyframe } \mathbf{Z}_{\text{kf}}] \longrightarrow [\text{SONIC Action Trunk } \mathbf{Z}_{\text{act}}] \longrightarrow [\text{Future Video } \mathbf{V}_{\text{fut}},\; \text{Future Motion } \mathbf{M}_{\text{fut}}]$$
     This directly satisfies two modes with one network:
     - **World Model Training & Imagination (`predict_world`)**: Given current image(s) $\mathbf{I}_{\le t}$ + any `50`-step SONIC token trunk $\mathbf{Z}_{\text{act}}$ (predicted by WAM, or encoded from human/SMPL/teleop, or candidate rollouts), the World Stream denoises $\hat{\mathbf{V}}_{\text{fut}}$ -> `Wan 2.1 VAE.decode` -> **pixel-level future RGB video**, and `MotionDecodeHead` outputs **future robot motion** (`43D q + root6d + 3D FK keypoints`) and **optional SMPL motion** (`24x6D + root`).
     - **Low-Latency Real-Time Control (`predict_policy`)**: Because $\mathbf{Z}_{\text{kf}}$ and $\mathbf{Z}_{\text{act}}$ do **not** depend on $\mathbf{V}_{\text{fut}}$ or $\mathbf{M}_{\text{fut}}$ in the causal block mask, real-time deployment can run **only** `[Obs -> Z_kf -> Z_act]` without computing or decoding future video pixels (`< 25 ms` on RTX 5090), while keeping full world-model co-training benefits!
2. **Subtask-Decomposing Keyframe Stream (`Z_kf`) & Progress/Completion Head**:
   - Given only `(I_<=t, s_t, L_T1)` during subtask $k$'s half-open interval $t \in [a_k, b_k)$, WAM predicts $\mathbf{Z}_{\text{kf}} = (\mathbf{z}_{\text{kf}}^{\text{vis}}, \mathbf{z}_{\text{kf}}^{\text{mot}})$ targeting the **end of active subtask $k$** ($t_{\text{kf}} = b_k - 1$). When execution advances into subtask $k+1$ ($t \in [a_{k+1}, b_{k+1})$), the target seamlessly shifts to $b_{k+1} - 1$.
   - $\mathbf{z}_{\text{kf}}^{\text{vis}}$ lives in the **exact `Wan 2.1 VAE` single-frame latent space**, decoding directly via frozen `Wan 2.1 VAE.decode` into the **pixel-level subtask keyframe image**.
   - $\mathbf{z}_{\text{kf}}^{\text{mot}}$ decodes into the **keyframe SONIC token & keyframe robot/SMPL posture**.
   - `ProgressHead` reads pooled `[Obs, Z_kf]` features to output `(subtask_progress, episode_progress, subtask_done_logit, task_done_logit)`.
3. **Carry-Safe `64D + 14D <-> 104D` Neck/Hand Bridge (Zero-Retrain `body_v5` Compatibility)**:
   - `HeadHandTokenizer` (`head_hand.py` L42–69) encodes joint angles using base-32 radix digits `value = 32 * coarse + fine`. Under continuous Flow Matching, a `31 -> 32` transition causes a full-scale `fine: 31 -> 0` cliff; a 1-bin desync causes a `3.1%` finger jump.
   - The wire packet contains 64 body FSQ values and 40 neck/hand values. The default 78D WAM trunk keeps the body values and 14 continuous next-tick joint commands. The design target is to reconstruct the packet from the predicted 50 Hz trajectory.
   - The current packet builder encodes each predicted command as a ten-sample held pose with zero velocity. This preserves the command with high precision but changes the 12 learned motion-context entries on moving examples. The reference tokenizer samples offsets 0 through 45 control ticks in increments of five. Re-encoding a trajectory therefore needs the current pose, estimated velocities and a policy for the last 0.9 s of lookahead. The `direct_104d` configuration trains the action head on all 104 wire entries and preserves the original context when the predicted entries are exact.
4. **Frozen-Anchor Multi-Modal SONIC `S0` (`UnifiedSonicPolicy`)**:
   - Anchors on `body_v5/final.pt` (`E_robot`, `FSQ`, `kin`, `control`) and trains pluggable `E_human`, `E_smpl`, `E_teleop` encoders + kinematic `MotionDecoder` into the exact same `104D` token space, followed by optional Newton SuperMimic multi-branch co-tuning.

---

## 2. System Architecture & Exact Tensor Contracts

### 2.1 Timing & Frequency Contract (Locked)
- **SONIC `S0` Control Clock**: `50 Hz` (`DT_NS = 20_000_000` ns = `20 ms`), `4 x 5 ms` substeps (`200 Hz` Newton / `1000 Hz` hardware PD).
- **WAM `S1` Action Trunk**: `H = 50` steps at `50 Hz` = **`1.00 s`** lookahead (`1:1` tick alignment with `S0`, zero token interpolation; configurable to `H = 80` for `1.60 s`).
- The default observation uses five `224 x 320` RGB frames per camera at `grid.dt_vis_ms = 200`. Target offsets are `[-800, -600, -400, -200, 0] ms` relative to the control anchor. Each sample takes the most recent captured frame at or before its target. Up to four camera slots are available, with a stable slot order and a `view_mask` for absent cameras.
- The world decoder predicts eight future frames at `grid.dt_future_vis_ms = 125`. Their target offsets are `[125, 250, 375, 500, 625, 750, 875, 1000] ms`. This covers the one-second control plan.
- The causal Wan 2.1 VAE encodes the five history frames followed by the eight future frames in presentation order. The `13 = 1 + 4 * 3` clip yields two context latents and two future latents. The subtask keyframe is encoded independently from one RGB frame.
- Checkpoints and caches bind the sampling grid. Regenerate the QC window index and latent cache when switching from an 8 Hz observation to the longer 5 Hz history.

### 2.2 Strict Tensor Schema

| Tensor Key | Shape | Dtype | Coordinate Frame & Units | Valid Mask / Guard |
| :--- | :--- | :--- | :--- | :--- |
| `obs.images` | `[B, V, 5, 3, 224, 320]` | `uint8` -> `bf16` | Camera optical RGB, normalized to `[-1, 1]` | `obs.view_mask: [B, V]` (`bool`) |
| `obs.proprio` | `[B, 10, 121]` | `fp32` | Pelvis-local `93D` body (`g, w, q-q0, qd, prev_a`) + `28D` neck/hand `(q, qd)` at `50 Hz` | Exact `tracking/tasks/state.py` |
| `obs.instruction_emb` | `[B, L_txt, D_vlm]` | `bf16` | Frozen `Cosmos-Reason1-7B` concatenated standardized layer features (512 tokens × 100352 features) for **T1** task | `obs.instruction_mask: [B, L_txt]` |
| `obs.anchor_ns` | `[B]` | `int64` | Monotonic episode capture clock in nanoseconds ($t_0$) | Strictly causal: all `obs` $\le t_0$ |
| `obs.rtc_prefix` | `[B, 50, D_act]` | `fp32` | Optional committed action trunk prefix (`0` if cold start) | `obs.rtc_mask: [B, 50]` (`bool`) |
| `sup.kf_vis_latent` | `[B, V, 1, 16, 28, 40]` | `bf16` | `Wan 2.1` single-frame latent at $t_{\text{kf}} = b_k - 1$, standardized by Wan latent stats | `sup.has_kf_vis: [B, V]` |
| `sup.kf_mot_target` | `[B, D_kf_mot]` | `fp32` | `78D` (or `104D`) SONIC token at $t_{\text{kf}}$ + `58D` pelvis-yaw-relative Tiangong pose (`43D q + 6D root_R + 3D root_dp + 6D wrists`) | `sup.has_kf_mot: [B]` |
| `sup.progress` | `[B, 2]` | `fp32` | `(p_sub, p_ep)` clamped to `[0.0, 1.0]` | `sup.has_subtask: [B]` masks `p_sub` |
| `sup.done` | `[B, 2]` | `fp32` | `(subtask_done, task_done)` in `{0.0, 1.0}` (`1.0` when $t_{\text{kf}} - t_0 \le \Delta_{\text{done}}$, default `0.10 s`) | `sup.has_subtask: [B]` masks `subtask_done` |
| `sup.action_trunk` | `[B, 50, 78]` (cfg `104`) | `fp32` | `64D` Body FSQ `[-1,1]` + `14D` neck/hand normalized `[-1,1]` over $t_0 + j \cdot 20\text{ ms}$ | `sup.action_mask: [B, 50]` |
| `sup.fut_vis_latent` | `[B, V, 2, 16, 28, 40]` | `bf16` | Causal `Wan 2.1` future video latents (`frames 5..12` of 13-frame clip) | `sup.has_fut_vis: [B, V]` |
| `sup.robot_motion` | `[B, 50, 58]` | `fp32` | Anchor-pelvis-yaw-aligned `43D q_rad + 3D root_pos + 6D root_rot6d + 6D wrist_pos`, Z-scored | `sup.robot_motion_mask: [B, 50]` |
| `sup.smpl_motion` | `[B, 50, 153]` | `fp32` | Optional SMPL: anchor-yaw-aligned `3D trans + 6D root_orient + 24x6D body_pose`, Z-scored | `sup.smpl_motion_mask: [B, 50]` |

### 2.3 Pelvis-Local & Anchor-Yaw Coordinate Convention
1. **Per-Tick SONIC Token Extraction (`sup.action_trunk`)**:
   - At future tick $j \in \{0, \dots, 49\}$ ($\tau_j = t_0 + j \cdot 20\text{ ms}$), `BodySonic.robot` encodes the `10`-step `0.1 s`-strided future window `[\tau_j, \tau_j + 0.1s, ..., \tau_j + 0.9s]` using `robot_rotation = R_Bref(\tau_j)` (the nominal pelvis rotation at tick $\tau_j$). At deployment, `BodySonic.control` receives the predicted token alongside measured `proprio` at tick $\tau_j$.
2. **Chunk-Origin Pelvis Yaw Frame (`sup.robot_motion`, `sup.smpl_motion`, `sup.kf_mot_target`)**:
   - Root translations and orientations over the chunk (and at $t_{\text{kf}}$) are expressed in the **gravity-aligned heading frame of the robot/human pelvis at anchor $t_0$** ($\mathbf{R}_{\text{yaw}}(t_0) \in SO(3)$, roll/pitch = 0, yaw = pelvis yaw at $t_0$). All `6D` rotations use Gram-Schmidt orthogonalization in explicit `fp32` (`torch.amp.autocast("cuda", enabled=False)`).

---

## 3. Unified Multi-Modal SONIC Executor (`S0`) Specification

### 3.1 Architecture (`src/tiangong_rehearsal/sonic/`)
`UnifiedSonicPolicy` wraps and extends `BodySonic(quantized=True, small=False, head_hand_conditioning=True)` + frozen `HeadHandTokenizer`:

1. **Shared Bottleneck & Decoders (Initialized from `body_v5/final.pt` + `head_hand.pt`)**:
   - Body Token Space: `2 slots x 32 dims = 64D`, 32-level FSQ (`[-1, 1]`).
   - Neck/Hand Token Space: `40D` (`8D` neck + `2 x 16D` hands), 32-level FSQ (`[-1, 1]`).
   - Physical Controller (`self.control`): `1314D -> (2048, 2048, 1024, 1024, 512, 512) -> 29D` body targets at `50 Hz`, plus `HeadHandTokenizer.decode` -> `14D` neck/hand targets (`43` total drives).
   - Body Kinematic Decoder (`self.kin`): `64D -> (2048, 1024, 512, 512) -> 10 x 64D` Tiangong reference window.
   - Optional Cross-Modal Kinematic Decoders (`self.smpl_kin`): `64D -> 10 x 153D` SMPL window (enabled when `smpl` modality is active).

2. **Pluggable Modality Encoders (`self.encoders: nn.ModuleDict`)**:
   - `"robot"` (Teacher / Anchor, loaded from `body_v5`): `10 x 64D -> 64D` body pre-FSQ logits `h_robot`, plus `HeadHandTokenizer.encode` -> `40D` `z_hh`.
   - `"human_ego"` (Human-1M ego camera + 3D hands):
     - Body branch: `10` future steps (`0.1 s` spacing) of head/camera pose (`pos 3D + rot 6D + lin/ang vel 6D` relative to current head yaw frame) + left/right wrist 3D poses (`2 x 9D`) + visibility flags (`2D`) = `10 x 35D` -> MLP `(1024, 1024, 512, 512)` -> `2 x 32D` pre-FSQ `h_human`.
     - Neck/Hand branch: `10` steps of head pitch/yaw proxy + left/right 21 hand keypoints (`2 x 21 x 3D` wrist-local) -> lightweight MLP predicting smooth normalized `14D` `(q_hh, qd_hh)` -> `HeadHandTokenizer.encode` -> `40D` `z_hh`.
   - `"smpl"` (SMPL / SMPL-X whole-body):
     - Body branch: `10` future steps (`0.1 s` spacing) of pelvis-relative root `(dp 3D, R_6d 6D, v 3D, w 3D)` + `24 x 6D` joint rotations = `10 x 159D` -> MLP `(2048, 1024, 512, 512)` -> `2 x 32D` pre-FSQ `h_smpl`.
     - Neck/Hand branch (when SMPL-X / MANO hand joints exist, else neutral/masked): MLP -> `14D` -> `HeadHandTokenizer.encode` -> `40D` `z_hh`.
   - `"teleop"` (VR 3-point + glove):
     - `10` steps (or causal `1`-step real-time mode with `time_in=1`) of HMD + 2 controller poses + 12 finger curls -> `h_teleop` + `z_hh`.

### 3.2 Two-Stage S0 Training Recipe
- **Stage S0-A (Offline Multi-Modal Bottleneck Alignment, Fast Supervised)**:
  - Freeze `encoders["robot"]`, `fsq`, `kin`, `control`, and `HeadHandTokenizer`.
  - Train active non-robot encoders (`human_ego`, `smpl`, `teleop`) and optional `smpl_kin` on paired/retargeted windows (`Human-1M <-> v01 Tiangong retarget`, `AMASS/OMOMO SMPL <-> Tiangong retarget`):
    $$\mathcal{L}_{\text{S0-A}} = 1.0 \cdot \|h_m - \text{sg}(h_{\text{robot}})\|_2^2 + 1.0 \cdot \|E_{\text{robot}}(K_{\text{body}}(z_m)) - \text{sg}(h_{\text{robot}})\|_2^2 + 0.01 \cdot \|K_{\text{body}}(z_m) - X_{\text{robot}}\|_2^2 + 1.0 \cdot \|\hat{q}_{\text{hh}, m} - q_{\text{hh, robot}}\|_1$$
    masked by per-frame `motion_ok` and hand visibility flags.
  - Hyperparameters: `AdamW`, `lr = 3e-4`, cosine decay to `1e-5`, batch size `512`, `30,000` steps (~25 min on 1 GPU).
- **Stage S0-B (Closed-Loop Newton SuperMimic Multi-Branch Co-Adaptation)**:
  - Warm-start `TrackingRunner (--method sm)` from Stage S0-A + `body_v5/final.pt` critic & dynamics model.
  - Per rollout environment lane, sample active encoder branch $m \sim \text{Categorical}(\text{robot}=0.4, \text{human\_ego}=0.4, \text{smpl}=0.2)$.
  - Keep `FSQ` and `HeadHandTokenizer` frozen; fine-tune `control` (`lr = 3e-5`) and non-robot encoders (`lr = 1e-4`) with auxiliary `L_align + L_recon` active so physical tracking error stays `< 20 mm` across all modalities.

---

## 4. Tiangong WAM (`S1`) Model & Loss Specification

### 4.1 Multi-Stream Token Sequence & Causal Block Attention Mask
All streams project to the DiT hidden dimension $D$ (e.g. `D = 1536` for `Wan2.1-1.3B` init, `D = 2048` for `Cosmos-2B` init, `D = 512` for `tiny_150m` test config) and concatenate into a single sequence divided into **4 ordered causal groups**:

1. **Group 0 — Observation Context (`clean / noise-augmented`, $\sigma = \sigma_c$, `is_denoised = False`)**:
   - `obs_vis_tokens` has shape `[B, V * 2 * 280, D]` on the base grid. Each camera has a view embedding and each patch has a temporal and spatial rotary position.
   - `obs_state_tokens`: `[B, 2, D]` (`StateEncoder` MLP mapping latest `proprio [B, 10, 121]` into 2 register tokens).
2. **Group 1 — Subtask Keyframe & Progress (`flow time` $\sigma_{\text{kf}} \in [0, 1]$)**:
   - `kf_vis_tokens`: `[B, V * 280, D]` (noisy `Wan 2.1` single-frame keyframe latent $\mathbf{z}_{\text{kf}, \sigma}^{\text{vis}}$ + `TimestepEncoder(sigma_kf)` + `view_embedding[v]`).
   - `kf_mot_token`: `[B, 2, D]` (noisy keyframe SONIC + pose latent $\mathbf{z}_{\text{kf}, \sigma}^{\text{mot}}$) + `prog_query_token`: `[B, 1, D]` (clean learnable query token at $\sigma=0$ for `ProgressHead`).
3. **Group 2 — SONIC Action Trunk (`flow time` $\sigma_{\text{act}} \in [0, 1]$, per-token $\sigma=0$ on RTC prefix)**:
   - `action_tokens`: `[B, 50, D]` (`ActionEncoder` MLP mapping noisy `50 x 78D` action trunk + per-step `TimestepEncoder(sigma_act_step)` + 1D temporal RoPE).
4. **Group 3 — Action-Conditioned Future World (`flow time` $\sigma_{\text{world}} \in [0, 1]$)**:
   - `fut_vis_tokens`: `[B, V * 2 * 280, D]` (noisy `Wan 2.1` future video latents $\mathbf{V}_{\text{fut}, \sigma}$ + `TimestepEncoder(sigma_world)` + 3D RoPE continuing from Group 0).
   - `fut_mot_tokens`: `[B, 50, D]` (optional learnable query/flow tokens when `enable_robot_motion_head` or `enable_smpl_motion_head` is `True`).

**Additive Self-Attention Block Mask (`M[q_group, k_group]`)**:
- `Group 0 (Obs)` attends to: `{0}`
- `Group 1 (Keyframe & Progress)` attends to: `{0, 1}`
- `Group 2 (Action Trunk)` attends to: `{0, 1, 2}`
- `Group 3 (Future Video & Future Motion)` attends to: `{0, 1, 2, 3}`
- **Cross-Attention in every DiT Block**: All groups `{0, 1, 2, 3}` cross-attend to `obs.instruction_emb` masked by `obs.instruction_mask`.

**Why this mask is optimal**:
1. **Exact Prefix-KV Caching & Truncation**: Truncating the sequence after Group 2 (`[Group 0, Group 1, Group 2]`) yields **bit-for-bit identical** representations for `Keyframe`, `Progress/Done`, and `Action Trunk` as running the full 4-group sequence! Thus `predict_policy()` never even instantiates Group 3 tokens at 50 Hz deployment.
2. **True Action-Conditioned World Simulation (`predict_world()`)**: Fixing Group 0 (`Obs`), optionally Group 1 (`Keyframe`), and passing **any** SONIC action trunk into Group 2 (with $\sigma_{\text{act}} = 0$, clean action tokens) allows Group 3 to denoise `(Future Video Latents, Future Robot/SMPL Motion)` conditioned directly on `(Current Image + Action Trunk)`!
3. **Teacher-Forced vs. Joint World Training**: During training, with probability `p_teacher_action = 0.3`, Group 2 receives clean ground-truth SONIC tokens ($\sigma_{\text{act}} = 0$) while Group 3 denoises future video & motion (pure forward dynamics supervision); with probability `0.7`, Groups 1, 2, and 3 are jointly noised with independent flow times $\sigma_{\text{kf}}, \sigma_{\text{act}}, \sigma_{\text{world}} \sim \text{Beta/LogitNormal}$ (joint policy + world supervision).

### 4.2 Decoding Heads & Loss Functions (`src/tiangong_rehearsal/wam/losses/`)
Flow time sampling follows GR00T 2 / SD3 shifted logit-normal (or uniform $\mathcal{U}[0, 1]$ configurable; default logit-normal $\mu=0.0, s=1.0$).

1. **Action Trunk Flow Loss ($\mathcal{L}_{\text{act}}$, weight `1.0`)**:
   - Masked velocity MSE over non-prefix valid steps (`valid = sup.action_mask & ~obs.rtc_mask`):
     $$\mathcal{L}_{\text{act}} = \frac{\sum_{b,t} \text{valid}_{b,t} \|\hat{\mathbf{v}}^{\text{act}}_{b,t} - (\boldsymbol{\epsilon}_{b,t} - \mathbf{a}_{0, b,t})\|_2^2}{D_{\text{act}} \sum_{b,t} \text{valid}_{b,t}}$$
2. **Action-Conditioned Future Video Flow Loss ($\mathcal{L}_{\text{fut\_vis}}$, weight `0.5`)**:
   - Velocity MSE on `Group 3` `fut_vis_tokens` masked by `sup.has_fut_vis`. Decoded at eval/vis via frozen `Wan 2.1 VAE.decode(concat(obs_lat, hat_fut_lat))[:, :, 5:]` -> `[B, V, 8, 3, 224, 320]` pixel RGB frames.
3. **Keyframe Visual & Motion Flow Loss ($\mathcal{L}_{\text{kf\_vis}}$ weight `0.5`, $\mathcal{L}_{\text{kf\_mot}}$ weight `0.5`)**:
   - Velocity MSE on `kf_vis_tokens` (masked by `sup.has_kf_vis`) and `kf_mot_token` (masked by `sup.has_kf_mot`).
   - At inference/vis, $\hat{\mathbf{z}}_{\text{kf}, 0}^{\text{vis}}$ decodes via `Wan 2.1 VAE.decode` -> `[B, V, 1, 3, 224, 320]` **pixel-level subtask keyframe image**; $\hat{\mathbf{z}}_{\text{kf}, 0}^{\text{mot}}$ decodes into keyframe SONIC token + keyframe robot pose.
4. **Future Motion Reconstruction & FK Consistency Loss ($\mathcal{L}_{\text{mot}}$, weight `0.3`, optional via config)**:
   - `MotionDecodeHead` maps `fut_mot_tokens` (which attend to `obs + action_trunk`) to:
     - `hat_robot_motion`: `[B, 50, 58]` (Huber loss on `43D q` + `3D root_pos` + `6D wrist_pos`, plus `fp32` geodesic/L2 loss on Gram-Schmidt `6D root_rot`, masked by `sup.robot_motion_mask`).
     - `hat_smpl_motion`: `[B, 50, 153]` (masked by `sup.smpl_motion_mask`; automatically `0.0` when batch has no SMPL labels, e.g., robot-only episodes).
     - Optional `L_fk_consistency` (weight `0.05`): Pure PyTorch kinematic consistency between `hat_robot_motion[..., :43]` and `BodySonic.kin(hat_a_0_body)` so predicted world motion and predicted SONIC tokens stay physically coherent.
5. **Subtask Progress & Completion Loss ($\mathcal{L}_{\text{prog}}$, weight `0.2`)**:
   - `ProgressHead` (`MLP: D -> D/2 -> 4`) predicts `(\hat{p}_sub, \hat{p}_ep, logit_done_sub, logit_done_ep)` from `prog_query_token`:
     $$\mathcal{L}_{\text{prog}} = \text{SmoothL1}(\text{sigmoid}(\hat{p}_{\text{sub}}), p_{\text{sub}})_{\text{masked}} + \text{SmoothL1}(\text{sigmoid}(\hat{p}_{\text{ep}}), p_{\text{ep}}) + \text{BCEWithLogits}(\text{logit}_{\text{done\_sub}}, d_{\text{sub}})_{\text{masked}} + \text{BCEWithLogits}(\text{logit}_{\text{done\_ep}}, d_{\text{ep}})$$

---

## 5. Subtask Keyframe Binding & Data Pipeline (`src/tiangong_rehearsal/wam/datasets/`)

### 5.1 Three-Subtask (Multi-Subtask) Boundary Rule
Given an episode annotated by `wam/annotations.py` with T1 global instruction `task` and ordered T2 subtask occurrences $[a_1, b_1), [a_2, b_2), \dots, [a_K, b_K)$ (`kind == "subtask"`):
1. For any training anchor timestamp $t_0$:
   - Locate the active subtask $k$ such that $t_0 \in [a_k, b_k)$.
   - Set **active keyframe target timestamp** $t_{\text{kf}}(t_0) = t_{\text{frame}}(b_k - 1)$ (the completion moment of subtask $k$).
   - Example on a 3-subtask task (`[Reach & Grasp, Slice, Place in Bowl]`):
     - For any $t_0$ inside Subtask 1 `[a_1, b_1)`: $t_{\text{kf}} = b_1 - 1$ (end of Subtask 1); `p_sub = (t_0 - a_1) / max(dt, t_{b_1-1} - a_1)`; `done_sub = 1` iff $t_{b_1-1} - t_0 \le 0.10\text{ s}$; `done_ep = 0`.
     - For any $t_0$ inside Subtask 2 `[a_2, b_2)`: $t_{\text{kf}} = b_2 - 1$ (end of Subtask 2); `done_ep = 0`.
     - For any $t_0$ inside Subtask 3 `[a_3, b_3)`: $t_{\text{kf}} = b_3 - 1$ (end of Subtask 3 = overall task completion); `done_ep = 1` iff $t_{b_3-1} - t_0 \le 0.10\text{ s}$.
2. **Fallback for T1-Only Episodes (`has_subtask = False`)**:
   - When an episode has a T1 instruction without T2 segments, treat the whole episode as $K=1$ with $t_{\text{kf}} = t_{\text{end}} - 1$, set `has_subtask = False` (masking `p_sub` and `done_sub`), while still supervising terminal keyframe `Z_kf`, `p_ep`, and `done_ep`.
3. **Offline Latent Pre-Caching (`cache_latents.py`)**:
   - Because `Wan 2.1 VAE`, `Cosmos-Reason1-7B`, and `UnifiedSonicPolicy` encoders are frozen during WAM training, provide an offline distributed CLI `python -m tiangong_rehearsal.wam.datasets.cache_latents` that precomputes shard-packed `.safetensors` / memory-mapped `.npy` latents keyed by `(dataset_sha256, vae_sha256, sonic_sha256)`. The `WAMEpisodeDataset` must support **both** cached-latent mode (for `5–10x` faster multi-node DiT training) and on-the-fly raw RGB + motion encoding mode (for validation, augmentation sweeps, and deployment parity tests) behind the exact same `WAMSupervisionBatch` output contract.

### 5.2 Compressed pretraining data

The Lance store has three versioned tables. Steps contain the 50 Hz state, previous 29D action and motion quality flags. Episodes contain capture clocks, the binding from camera rows to original presentation timestamps, T1/T2 annotations, source IDs and runs of eligible anchors. The media table contains chunks of the original compressed video bytes, deduplicated by SHA-256 across episodes and snapshots. Publishing updated labels and QC reuses the existing media version. The commit pins all three versions, normalization SHA-256, provenance and the visual history used for QC. The loader stages requested media files in `WAM_MEDIA_CACHE` (set this to node-local NVMe) and seeks to the requested presentation timestamps. The node cache evicts least-recently-used videos to fit `WAM_MEDIA_CACHE_BYTES` (64 GiB by default), allowing one larger source file while in use. The observation, future and keyframe share one crop per training window.

Human-1M episodes use the latest available retargeted root and joint pose at each control tick. Joint and root velocities use backward differences on the source capture clock. The previous action is the preceding tick’s retargeted body target in the 29D controller convention. Episode metadata identifies the source of each proxy. A missing previous target, invalid derivatives, stale captures and invalid reference targets have explicit QC masks. The frozen robot SONIC encoder supplies the action labels for these retargeted demonstrations.

Convert an admitted retarget manifest and its verified language index directly to a pretraining snapshot:

```bash
python -m tiangong_rehearsal.wam.datasets.lance_store \
  --config configs/wam/stage1_pretrain.yaml --retarget-manifest "$RETARGET/training.json" \
  --annotations "$ANNOTATIONS" --stats "$NORM_STATS" --out "$LANCE_DIR"
```

Pass the emitted `manifest`, `manifest_sha256`, `norm_stats` and `norm_stats_sha256` as `data.*` overrides to the trainer or latent-cache CLI. Set `data.mixture` to the modalities in the snapshot (for a Human-1M-only run use `{human_ego: 1.0, robot: 0.0, smpl: 0.0}`). Add `--catalog` to include measured robot or other compressed-media episodes in the same snapshot. Each catalog entry identifies its sensor safetensors file and SHA-256, ordered video paths (null for a missing camera), modality, split, source, task and occurrences. The sensor file provides per-camera int64 `image_pts` aligned with `image_ns`. Use the immutable commit filename for reproducible training. One native Reason1 embedding is shared by all cached windows with the same instruction.

---

## 6. Hyperparameters & Staged Training Plan

### 6.1 Network & Optimizer Defaults (`configs/wam/base_groot2.yaml`)
- **DiT Backbone**:
  - The production `cosmos_predict2_5` model uses 28 blocks, width 2048, 16 heads, MLP width 8192, and the native EMA text projection from 100352 to 1024. Its patch input includes 16 video channels, the conditioning indicator and the spatial padding mask. All native parameter names and shapes must load strictly.
  - Legacy `pretrained_1_3b` is available through `base_turbo.yaml` for existing Wan2.2/Reason2 runs.
  - `tiny_150m` (CI / Smoke / Fast Ablation): `hidden_size=512`, `num_layers=8`, `num_heads=8`, `ffn_dim=2048`.
- **Training Hyperparameters**:
  - Precision: `bf16` mixed precision (`fp32` master weights + `fp32` rotation/FSQ guards), activation checkpointing enabled on DiT blocks for `>= 1.3B`.
  - Optimizer: `AdamW(lr=5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)` (exclude biases, 1D norms, and embeddings from weight decay).
  - LR Schedule: `WSD` (`warmup_steps=1000`, `stable_ratio=0.75`, `cosine_decay_ratio=0.20`, `min_lr_ratio=0.1`).
  - EMA: `decay=0.9995` updated every step; validation & inference always evaluate EMA weights.
  - Grad Clip: `max_norm = 1.0`.
  - Batch Size: Per-GPU `8–16`, `grad_accum = 2`, 8x A800 global batch `128–256`.

### 6.2 Three-Stage WAM Training Curriculum (Following GR00T 2 Sec. 4.1 + Sec. I.2)
1. **Stage WAM-1 (Multi-Modal World + Keyframe + Unified SONIC Pretraining, `30k–50k` steps, `lr=5e-5`)**:
   - Mixture: Human-1M ego-video (with `S0` `human_ego` SONIC tokens + T1/T2 subtasks) + SMPL motion-video + Tiangong retargeted corpus.
   - Trains all 4 capabilities jointly: Subtask Keyframe `Z_kf`, Progress/Done, 50-step SONIC Action Trunk, and Action-Conditioned Future Video + Motion.
2. **Stage WAM-2 (Tiangong Embodiment Post-Training, `20k–30k` steps, `lr=3e-5`)**:
   - Upweight verified Tiangong 43-DoF trajectories + real/sim robot camera views (`80%` robot, `20%` co-train human regularization to preserve open-vocabulary language generalization, per GR00T 2 Sec. 4.4.3).
3. **Stage WAM-3 (Noisy-Prefix RTC Fine-Tuning, `5k` steps, `lr=1e-5`)**:
   - Enable RTC prefix conditioning: sample prefix length $d \sim \mathcal{U}\{4, \dots, 20\}$ ticks (`80–400 ms`), perturb prefix actions with $\mathcal{N}(0, 0.1^2)$, set flow time $\sigma=0$ on prefix slots, supervise velocity on remaining `50 - d` steps.

---

## 7. Inference, Evaluation & S1–S0 Deployment Architecture

### 7.1 Two Explicit Inference Entrypoints on `WAMPredictor`
1. `predict_policy(obs: WAMObservationBatch, num_steps: int = 2, decode_keyframe_rgb: bool = False) -> PolicyOutput`:
   - Runs **only** `Groups {0, 1, 2}` (`Obs -> Keyframe/Progress -> 50-step SONIC Action Trunk`).
   - Default `num_steps = 2` Euler steps (`sigma: 1.0 -> 0.5 -> 0.0`), caches Group 0 `Obs` self-attention K/V and Cosmos text cross-attention K/V on step 0 and reuses them on step 1!
   - Applies `SonicBridge.to_s0_packet()` -> outputs `SonicActionPacket(body_fsq=[B, 50, 64], head_hand_fsq=[B, 50, 40], head_hand_cmd_rad=[B, 50, 14], subtask_progress, episode_progress, subtask_done, task_done)`.
   - When `decode_keyframe_rgb=True` (e.g., at subtask transitions or debug monitor), decodes `kf_vis_latent` via `Wan 2.1 VAE.decode` into the predicted `224x320` subtask keyframe image.
2. `predict_world(obs: WAMObservationBatch, sonic_action_trunk: torch.Tensor, num_steps: int = 4) -> WorldRolloutOutput`:
   - Takes current image(s) + proprio + **any** `50`-step SONIC action trunk (`[B, 50, 104]` or `[B, 50, 78]`), sets Group 2 to clean conditioning ($\sigma_{\text{act}} = 0$), and denoises Group 3 (`Future Video Latents + Future Robot/SMPL Motion`).
   - Decodes `fut_vis_latent` via `Wan 2.1 VAE.decode` -> `[B, V, 8, 3, 224, 320]` pixel-level future world video + `50`-step 3D robot/SMPL motion trajectory.

### 7.2 Asynchronous `1–2 Hz` S1 <-> Synchronous `50 Hz` S0 Execution Loop
- **`RealTimeChunkBuffer` (`wam/inference/rtc_buffer.py`)**:
  - Maintains a monotonic nanosecond timeline anchored at each chunk's `obs.anchor_ns`.
  - Replans every `replan_interval_ticks = 20` (`0.40 s` = `2.5 Hz`, leaving `0.60 s` = `30` ticks safety margin inside the `50`-tick horizon).
  - When requesting a new chunk at $t_{\text{now}}$, extracts the already-committed prefix `[t_req .. t_req + d_est)` to pass as `obs.rtc_prefix` into `predict_policy`, then atomically swaps the tail at $t_{\text{req}} + d_{\text{est}}$.
  - **Task Completion State Machine**: When EMA-smoothed `task_done_prob > 0.85` AND `episode_progress > 0.90` for `N_confirm = 2` consecutive replans, transitions status to `COMPLETED` and commands SONIC `S0` to smoothly hold the final keyframe standing/rest token rather than extrapolating out-of-distribution motion.
- **`DeployContract` Verification (`wam/contracts/deploy_contract.json`)**:
  - Checked on both `WAMServer` startup and `SonicClient` handshake:
    - `schema_version == 1`
    - `control_hz == 50`, `action_horizon == 50`, `dt_ns == 20_000_000`
    - `drive_names == control_joints()` (exact 43 Tiangong + Revo2 joint names)
    - `sonic_body_checkpoint_sha256` & `head_hand_checkpoint_sha256` match loaded `S0` weights
    - `norm_stats_sha256` matches loaded dataset normalization JSON

---

## 8. File-by-File Directory Structure

```text
configs/
├── sonic/
│   ├── unified_v6_align.yaml
│   └── unified_v6_supermimic.yaml
└── wam/
    ├── base_turbo.yaml
    ├── smoke_tiny.yaml
    ├── stage1_pretrain.yaml
    ├── stage2_tiangong_sft.yaml
    └── stage3_rtc.yaml

src/tiangong_rehearsal/
├── sonic/
│   ├── __init__.py
│   ├── config.py                  # UnifiedSonicConfig dataclass + safe YAML loader
│   ├── encoders.py                # HumanEgoEncoder, SmplEncoder, TeleopEncoder
│   ├── unified_policy.py          # UnifiedSonicPolicy (loads body_v5/final.pt + head_hand.pt)
│   ├── align_losses.py            # L_align, L_cycle, L_recon, L_hh with visibility masks
│   └── train_align.py             # CLI trainer for Stage S0-A + export for Stage S0-B SM
│
└── wam/
    ├── annotations.py             # [Existing] T1/T2 binding
    ├── reference.py               # [Existing] 43-drive ordering & TokenPlan
    ├── configs/
    │   ├── __init__.py
    │   └── schema.py              # WAMExperimentConfig + inheritance + --set overrides
    ├── contracts/
    │   ├── __init__.py
    │   ├── tensors.py             # WAMObservationBatch, WAMSupervisionBatch, shape/leakage assertions
    │   └── deploy_contract.py     # DeployContract serialization & fail-loud startup validator
    ├── tokenizers/
    │   ├── __init__.py
    │   ├── base.py                # VideoTokenizer, LanguageEncoder, SonicBridge Protocols
    │   ├── video_wan.py           # Frozen Wan 2.1/2.2 VAE wrapper (causal 1+4k & single-frame kf)
    │   ├── video_patch_debug.py   # Lightweight invertible patch codec ONLY for fast CPU unit tests
    │   ├── language_vlm.py        # Frozen Cosmos language encoder + SHA-256 embedding cache
    │   └── sonic_bridge.py        # Carry-safe 64D+14D <-> 104D SONIC S0 packet bridge
    ├── datasets/
    │   ├── __init__.py
    │   ├── manifest.py            # Snapshot SHA-256 verification, norm stats, window QC index
    │   ├── subtask_keyframe.py    # Pure functions binding t_0 -> active subtask k end (b_k - 1) & progress
    │   ├── lance_store.py         # Versioned compressed sources and PTS window reader
    │   ├── retarget.py            # Causal Human-1M state and previous-target conversion
    │   ├── cache_latents.py       # Distributed CLI pre-computing Wan + Cosmos language + SONIC latents
    │   └── episode_dataset.py     # Causal camera and 50 Hz control slicer, mixture sampler, DataLoader cursor
    ├── models/
    │   ├── __init__.py
    │   ├── attention_mask.py      # 4-group causal block mask [Obs -> KF -> Act -> World]
    │   ├── dit_cosmos.py          # Native Cosmos-Predict2.5 base projections and blocks
    │   ├── dit_backbone.py        # MultiStreamDiT (Wan2.1-1.3B pretrained loader + tiny_150m builder)
    │   ├── heads.py               # StateEncoder, KeyframeHead, ActionHead, MotionDecodeHead, ProgressHead
    │   └── wam_model.py           # Top-level WAMModel unifying train forward & cached step forward
    ├── losses/
    │   ├── __init__.py
    │   ├── flow_matching.py       # Shifted logit-normal sampler + masked velocity MSE
    │   ├── motion_fk.py           # FP32 6D rotation loss, Robot/SMPL Huber, BodySonic.kin FK consistency
    │   ├── progress.py            # Subtask/episode SmoothL1 + completion BCE loss
    │   └── bundle.py              # WAMLossBundle aggregating weighted terms & metric dict
    ├── trainer/
    │   ├── __init__.py
    │   ├── distributed.py         # DDP / FSDP2 setup, BF16 context, deterministic seeding
    │   ├── scheduler_ema.py       # WSD LR scheduler + EMA model tracker
    │   ├── checkpoint.py          # Atomic save/load with RNG + DataLoader state + deploy_contract.json
    │   └── train_loop.py          # CLI entrypoint, grad accum, deterministic val, W&B video/kf logger
    ├── inference/
    │   ├── __init__.py
    │   ├── predictor.py           # WAMPredictor: predict_policy() & predict_world() with KV cache
    │   └── rtc_buffer.py          # RealTimeChunkBuffer (noisy-prefix RTC + task_done state machine)
    ├── evaluation/
    │   ├── __init__.py
    │   ├── offline_eval.py        # Action L1/FSQ match, FK mm error, PSNR/SSIM (KF & World), Done F1
    │   └── sim_eval.py            # Closed-loop WAM (S1) + UnifiedSonic (S0, 50Hz) in Tiangong Newton env
    └── deployment/
        ├── __init__.py
        ├── server.py              # ZeroMQ / msgpack S1 inference server with contract handshake
        └── sonic_client.py        # 50Hz S0 execution loop feeding Tiangong hardware / Newton sim

tests/wam/
├── test_contracts_and_causality.py
├── test_subtask_keyframe_binding.py
├── test_sonic_bridge_and_unified_s0.py
├── test_attention_mask_and_truncation.py
├── test_single_batch_overfit.py
├── test_checkpoint_exact_resume.py
└── test_e2e_newton_closed_loop_smoke.py
```

---

## 9. Phased Implementation Plan & Acceptance Gates

### Phase 1: Configs, Strict Contracts & Unified Multi-Modal SONIC (`S0`)
- **Deliverables**: `wam/configs/`, `wam/contracts/`, `wam/tokenizers/sonic_bridge.py`, and `sonic/` (`UnifiedSonicPolicy` loading `body_v5/final.pt` + `head_hand.pt`, adding `human_ego`, `smpl`, `teleop` encoders and `train_align.py`).
- **Acceptance Gate (`pytest tests/wam/test_sonic_bridge_and_unified_s0.py`)**:
  1. Load real `body_v5/final.pt` + `head_hand.pt` (verify SHA `2cf6019f...`), run `SonicBridge` carry-safe roundtrip `ref -> 78D -> 104D -> decode`, assert neck/hand angle max error `< 0.2 deg` with zero base-32 carry spikes across `0..1023` sweep.
  2. Run 50 steps of `train_align.py` on synthetic/pilot paired `(robot, human_ego, smpl)` batch; assert `L_align`, `L_cycle`, `L_recon` monotonically decrease and `UnifiedSonicPolicy.step_controller_50hz` outputs identical `29D` actions on `"robot"` branch as raw `BodySonic` (`max_abs_diff < 1e-6`).
  3. Assert `DeployContract` raises `ContractMismatchError` when drive order, `dt_ns`, or checkpoint SHA is altered.

### Phase 2: Causal 50 Hz Dataset, 3-Subtask Keyframe Binding & Latent Cache
- **Deliverables**: `wam/datasets/` (`subtask_keyframe.py`, `manifest.py`, `episode_dataset.py`, `cache_latents.py`) + `wam/tokenizers/video_wan.py` & `language_vlm.py`.
- **Acceptance Gate (`pytest tests/wam/test_contracts_and_causality.py tests/wam/test_subtask_keyframe_binding.py`)**:
  1. **Zero Future Leakage Test**: Construct a multi-subtask episode; compute `batch_A = dataset[idx]` at anchor $t_0$. Corrupt all raw RGB frames, joint angles, and timestamps strictly after $t_0$ with `NaN` / random noise in a copy; assert `batch_B.obs` equals `batch_A.obs` **bit-for-bit** (`torch.equal`).
  2. **3-Subtask Transition Test**: On an episode with 3 contiguous subtasks `[0.0..1.2s), [1.2..2.8s), [2.8..4.0s)`, sweep $t_0$ across all three intervals and assert `t_kf` switches cleanly `b_1-1 -> b_2-1 -> b_3-1`, `p_sub` resets `0->1` per subtask, `p_ep` grows monotonically `0->1`, and `done_ep == 1` only near `4.0s`.
  3. **Wan VAE Shape & Causal Check**: Verify `13`-frame clip (`5` obs + `8` fut) encodes so the first `2` latent frames match `encode(5_obs_frames)` (`max_abs_diff < 1e-4`), confirming zero future visual leakage inside the causal Video VAE.

### Phase 3: Multi-Stream WAM DiT, Keyframe/World Decoders & Losses
- **Deliverables**: `wam/models/`, `wam/losses/`, `wam/inference/predictor.py`.
- **Acceptance Gate (`pytest tests/wam/test_attention_mask_and_truncation.py tests/wam/test_single_batch_overfit.py`)**:
  1. **Causal Truncation Invariance Test**: Assert `WAMModel` forward on `[Group 0, Group 1, Group 2]` produces **identical** `kf_vel`, `prog_logits`, and `action_vel` (`max_abs_diff < 1e-5` in `fp32`) regardless of whether `Group 3 (Future World)` is appended or what values `Group 3` holds.
  2. **Action-Conditioned World Sensitivity Test**: Fix `obs` and vary `sonic_action_trunk` (`action_A != action_B`) in `predict_world(obs, action)`; assert predicted `future_video_latent` and `future_robot_motion` change non-trivially (`norm_diff > 1e-2`), proving `Action + Image -> Future World` gradients and conditioning are wired properly.
  3. **Single-Batch Overfit Test**: Train `smoke_tiny.yaml` for 150 steps on 2 pilot windows; assert total loss drops by `> 90%` and every individual head (`L_act`, `L_fut_vis`, `L_kf_vis`, `L_kf_mot`, `L_mot`, `L_prog`) converges cleanly without NaNs under `bf16` autocast.

### Phase 4: Distributed Trainer, Atomic Checkpoint Resume & Evaluation
- **Deliverables**: `wam/trainer/`, `wam/evaluation/offline_eval.py`.
- **Acceptance Gate (`pytest tests/wam/test_checkpoint_exact_resume.py`)**:
  1. Train uninterrupted for 20 steps (`run_A`), saving checkpoint at step 10. Resume from step-10 checkpoint for steps 11..20 (`run_B`). Assert step-20 loss and model parameter norms match within floating-point tolerance (`< 1e-5`), and `deploy_contract.json` exists inside every checkpoint folder.

### Phase 5: Noisy-Prefix RTC, Newton 50 Hz Closed-Loop Eval & S1–S0 Deployment
- **Deliverables**: `wam/inference/rtc_buffer.py`, `wam/evaluation/sim_eval.py`, `wam/deployment/`.
- **Acceptance Gate (`pytest tests/wam/test_e2e_newton_closed_loop_smoke.py`)**:
  1. Spin up `WAMPredictor` (`S1`) + `RealTimeChunkBuffer` + `UnifiedSonicPolicy` (`S0` loaded with `body_v5/final.pt` + `head_hand.pt`) inside the `50 Hz` Tiangong Newton environment (`sim_eval.py`).
  2. Execute 100 physics control steps (`2.0 s`, spanning 5 asynchronous RTC replans), verify all `43` joint torque/position commands remain finite and within hardware bounds, verify `predict_world` decodes valid `[224, 320, 3]` future & keyframe images, and verify `COMPLETED` state triggers cleanly when `task_done` crosses threshold.
