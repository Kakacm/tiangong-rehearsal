# Third-party code and assets

## Vendored source code

Each directory under `src/tiangong_rehearsal/third_party/` holds an unmodified copy of upstream files plus that project's license, except where noted.

| Directory | Upstream | Revision | License | Changes |
| --- | --- | --- | --- | --- |
| `gear_sonic/` | [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) `gear_sonic/` | `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda` | Apache-2.0 | Only the 16 modules imported by the tracker. `gear_sonic.` absolute imports in `trl/trainer/ppo_trainer.py` and `ppo_trainer_aux_loss.py` rewritten as relative imports. |
| `supermimic/learner_utils.py` | [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) `src/supermimic/learners/learner_utils.py` | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` | Apache-2.0 | None |
| `dex_supermimic/rotations.py` | DEX SuperMimic training package `SuperMimic_pelvis_xy5cm_100k_training_20261110`, `supermimic/rotations.py` | archive of 2026-11-10 | MIT (ETH Zurich, Chong Zhang) | None |

## External sources (not in git)

Installed by `scripts/setup_env.sh` from the directory linked as `external/`.

| Package | Source | Revision |
| --- | --- | --- |
| IsaacLab (`isaaclab`, `isaaclab_newton`, `isaaclab_ov`, `isaaclab_physx`, `isaaclab_visualizers`, `isaaclab_assets`, `isaaclab_contrib`) | IsaacLab snapshot vendored in the DEX training package | 3.0.0 |
| Newton | [newton-physics/newton](https://github.com/newton-physics/newton) | `71eeba16a717d4dcf0b9dd7056a7b6f863054dc3` (tree `ad1a8194`) |

## Robot assets (not in git)

Kept outside the repository (about 710 MB of meshes) and linked as `assets/` by `scripts/setup_env.sh`; `TIANGONG_ASSETS` overrides the location. Only the files referenced by the MJCF/URDF models were copied; each model directory keeps its `provenance.json` when the source had one.

| Directory | Source |
| --- | --- |
| `assets/robots/tiangong3_revo2_pro_silver/` | `tg_harness/components/kitchen/workspace/tiangong3_revo2_pro_silver_20260918`. Revo2 geometry from [BrainCoTech/brainco-description](https://github.com/BrainCoTech/brainco-description) `f332a6f0`, which ships no license at that revision. |
| `assets/robots/tiangong3/urdf/tiangong3.urdf` | `groot_deploy_framework/xsim_mujoco/resources/tiangong3/urdf/tiangong3.urdf` (neck joints only; meshes not needed) |
| `assets/robots/tiangong3/urdf/tiangong3_head_up15_down45.urdf` | Corrected head range from the head field-of-view study |
| `assets/robots/dex/` | DEX training package `data/dex_description/` and `config/dex_identified.json` |
| `assets/cameras/head_factory.json` | `tg_harness/hardware/evidence/head_factory.json`, Orbbec Gemini 336 factory calibration |
