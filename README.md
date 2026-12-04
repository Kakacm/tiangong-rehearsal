# Tiangong Rehearsal

将 Human-1M 第一视角人体动作重定向到天工 3.0（Revo2 灵巧手），并以 SuperMimic 可微世界模型加速训练 SONIC 全身跟踪器，与 PPO 在同等闭环质量下比较训练耗时。

## 仓库结构

```text
src/tiangong_rehearsal/
├── retarget/      Human-1M → 天工腰、臂、颈、手的离线重定向（python -m tiangong_rehearsal.retarget）
├── tracking/      SONIC 策略、SuperMimic / PPO 训练、Newton 环境、评测与可视化
├── wam/           上层世界动作模型的数据与参考调度
├── third_party/   固定版本的上游代码（gear_sonic 子集、SuperMimic learner_utils、DEX rotations）
└── paths.py       资产、配置与数据目录
assets/            天工 3 + Revo2 MJCF/URDF、DEX 身体与辨识参数、头部相机标定（不进 git，由脚本链接）
configs/           头部限位与站姿
scripts/           环境安装、服务器检查、训练启动
tests/             单元与集成测试
docs/              重定向、跟踪器与 SuperMimic × SONIC 方案文档
```

## 安装

需要 Linux x86_64、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。git 只管理代码、配置和文档。机器人资产（约 710 MB 网格）和 IsaacLab / Newton 固定源码快照放在仓库外，由脚本分别链接为 `assets/` 和 `external/`：

```bash
scripts/setup_env.sh --assets /path/to/tiangong-rehearsal-assets --deps /path/to/tiangong-rehearsal-deps --data /path/to/data
```

`--assets` 目录结构见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。`--deps` 目录包含 `IsaacLab/`（3.0.0 快照）、`newton/`（提交 `71eeba16`）和 `newton-source.json`。只做重定向和 WAM 数据处理时用 `scripts/setup_env.sh --core`，不需要 IsaacLab。

## 数据目录

数据集、参考缓存、检查点和运行输出都不进 git，统一放在 `TIANGONG_DATA`（默认是仓库内被忽略的 `data/`，可用 `--data` 链接）。跟踪器使用的子目录：

| 路径 | 内容 |
| --- | --- |
| `m2/human1m_100h/` | 重定向后的 Human-1M 训练集与 `training.json` |
| `tracking/S2/asset/` | 43 驱动浮动基座 MJCF（`python -m tiangong_rehearsal.tracking.asset` 生成） |
| `tracking/S3/` | 50 Hz 参考索引（`python -m tiangong_rehearsal.tracking.reference`） |
| `tracking/hand_passthrough/reference_cache/` | 手角标定参考缓存（`python -m tiangong_rehearsal.tracking.calibration.data`） |

## 常用命令

```bash
uv run pytest                                                     # 全部测试；缺少数据时相关用例自动跳过
uv run python -m tiangong_rehearsal.retarget v01 --shard "$SHARD" --episode 102 --out "$TIANGONG_DATA/v01_102"
uv run python -m tiangong_rehearsal.tracking.train --preset body_v1 --method sm --out "$TIANGONG_DATA/tracking/run" \
    --wandb-project tiangong-rehearsal                            # 可选：同步到 W&B
scripts/server_check.sh --gpu 0                                   # 新服务器的软硬件与测试检查
```

训练记录以运行目录中的 `training.jsonl`、`eval-*.json` 和 `result.json` 为准。加 `--wandb-project` 后由 rank 0 同步到 W&B：`train/*` 为每轮回报、终止率、世界模型与策略损失和分项奖励，`time/*` 为各阶段耗时与采样速率，`eval/*` 为周期评测，`baseline/*`、`final/*` 写入 summary。`--wandb-group` 可把一组 SuperMimic / PPO 计时对照归在一起，服务器无外网时设 `WANDB_MODE=offline`，之后用 `wandb sync` 上传。`scripts/start_body.sh` 与 `scripts/start_passthrough.sh` 默认写入 `tiangong-rehearsal` 项目，`WANDB_MODE=disabled` 可关闭。

可选环境变量：`HUMAN1M_CHECKPOINT_A_SHARD`（检查点 A 的 Human-1M shard，供 v0.1 回归测试）、`DEX_RETARGET_ROOT`（DEX 重定向对照）、`TIANGONG_MJCF`（替换默认机器人模型）。

## 文档

- [重定向](docs/retarget.md)
- [SONIC 跟踪器](docs/tracking.md)
- [SuperMimic 加速 SONIC 方案 v0.1](docs/supermimic_sonic_wam_v0.1.md)
- [第三方代码与资产来源](THIRD_PARTY_NOTICES.md)
