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

## Unified SONIC 和 Tiangong WAM

S0 使用冻结的 `body_v5` 和头手分词器。S1 在默认的 78 维连续空间生成 50 个控制步，服务器与客户端交换原生 104 维 SONIC 包。训练、离线评估和 Newton 闭环共用预测器的策略与世界解码路径。控制频率为 50 Hz。默认每路相机以 5 Hz 取过去 0.8 秒的 5 帧，最多 4 路。世界模型以 8 Hz 预测未来 1 秒的 8 帧。切换历史采样频率时，须按新配置重建窗口索引和潜变量缓存。[实现规范](docs/wam_sonic_implementation_spec.md)

### 数据与权重

使用 tracking 环境运行下列入口。将身体检查点放到 `configs/sonic/unified_v6_align.yaml` 解析出的 `body_checkpoint` 路径，并保留该运行的 `setup.json`。头手权重从 `data/tracking/head_hand/tokenizer_v1/head_hand.pt` 读取。模型路径接受本地目录或已缓存的 Hugging Face 模型标识。Wan 2.2 VAE 也接受原始键名的单文件 safetensors。单文件加载使用官方发布的均值、标准差与网络配置。[Wan 2.2 VAE 配置](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/main/vae/config.json)

每个原始 episode 是一个 safetensors 文件。采集端负责标定坐标和记录上一次实际下发的身体动作。每条记录声明来源、训练或验证 split、全局 T1 指令和采集时钟。记录的主要字段如下。

| 字段 | 存储约定 |
| --- | --- |
| `state_ns`, `state`, `prev_action`, `neutral` | 50 Hz int64 纳秒、`[N,104]`、`[N,29]`、`[43]`。状态由现有 `tracking.tasks.state.state` 打包，浮点量使用 fp32 |
| `image_ns`, `images`, `view_mask` | 独立相机时钟，uint8 RGB `[V,F,3,H,W]`，布尔 `[V]` |
| `frame_ns`, `motion_ok` | 原始注释帧的 int64 纳秒，控制时间轴上的布尔质检掩码 |
| `wrists_world`, `robot_motion_ok` | 可选的世界坐标腕点 `[N,2,3]`（米）和机器人运动标签掩码。腕点可由仓库中的 Tiangong FK 计算 |
| `smpl_pose`, `smpl_ok` | 可选的 fp32 `[N,153]` 和布尔 `[N]`。根平移单位为米，根和 24 个关节的旋转采用连续两列的 6D 表示 |
| 非机器人 S0 输入 | `human_ego`、`smpl` 或 `teleop` 的逐锚点特征窗 `[N,T,D]` 以及可选 `<modality>_hand`。原始传感器可用 `sensor.*` 字段，由 `sonic.encoders.sensor_features` 计算窗口起点的朝向坐标系 |

目录 JSON 的 `episodes` 列表包含 `episode_id`、`path`、`split`、`modality`、`task`、`occurrences`。有现成 T1/T2 索引时，可在目录顶层提供 `annotations` 和 `annotations_sha256`，通过 episode ID 接入 `wam.annotations` 的半开区间。归一化 JSON 为 `robot_motion` 和 `smpl_motion` 各保存训练集的 `mean` 与正数 `std` 数组，长度分别为 58 和 153。未来机器人运动按关节、根平移、根旋转、双腕排序并使用训练集统计量。关键帧动作后按关节、根旋转、根平移、双腕排序，保留弧度与米。

### 训练与评估入口

在实验 YAML 中通过 `base_config` 继承相应阶段配置，绑定 `data.manifest`、`data.manifest_sha256`、`data.norm_stats`、`data.norm_stats_sha256` 和本机权重路径。所有入口支持重复的 `--set key.subkey=value`。

```bash
python -m tiangong_rehearsal.wam.datasets.manifest --config experiment.yaml --catalog catalog.json --out manifest.json
torchrun --standalone --nproc-per-node=2 -m tiangong_rehearsal.wam.datasets.cache_latents --config experiment.yaml --out runs/latents
torchrun --standalone --nproc-per-node=2 -m tiangong_rehearsal.wam.trainer.train_loop --config experiment.yaml --out runs/wam --set data.cache_dir=runs/latents --set train.parallel=fsdp2
python -m tiangong_rehearsal.wam.evaluation.offline_eval --config experiment.yaml --checkpoint runs/wam/step-00001000
python -m tiangong_rehearsal.wam.deployment.server --config experiment.yaml --checkpoint runs/wam/step-00001000
```

将索引命令打印的 SHA-256 写入实验配置后再建立缓存。将 `data.cache_dir` 留空可在线编码 RGB 与运动，训练时执行随机 95% 空间裁剪。训练入口的 `--resume` 指向完整的步数目录，沿用原配置与 rank 拓扑。进入 WAM-2 或 WAM-3 时，在新阶段的命令中传入 `--init-from 上一阶段检查点目录` 和新的 `--out`。训练器读取上一阶段的 EMA，并从新阶段的第一个学习率和采样游标开始。可用 `python -m tiangong_rehearsal.wam.evaluation.benchmark --config experiment.yaml --checkpoint runs/wam/step-00001000` 分别测量已编码观测和原始 RGB 的双步策略延迟。部署预热用本次任务的 T1 和相机历史编译固定形状内核，完成后才建立首个 50 步动作段。

离线评估使用 EMA，并报告动作误差、FSQ 命中率、FK 毫米误差、关键帧和未来视频的 PSNR/SSIM，以及完成 F1。

S0-A 使用权重安全加载的配对张量字典。输入包括 `robot [B,10,64]`、活动传感器分支的特征窗、`motion_ok [B,10]`，以及头手监督所需的 `hh_target [B,14]` 和 `hand_visible [B,2]`。S0-B 通过现有 TrackingRunner 的 `--unified-config` 和 `--warm-start` 读取导出的 EMA、critic 和 dynamics。在 SuperMimic 配置中设置 `paired_window_dir`，每个参考段以 `<archive_sha256>-<first_ns>.npz` 提供相同时间轴的 `timestamp_ns` 和逐锚点传感器特征窗。对齐权重用于 WAM 前，须在 SONIC 配置中绑定 `unified_checkpoint` 及其 `unified_sha256`。

```bash
python -m tiangong_rehearsal.sonic.train_align --config configs/sonic/unified_v6_align.yaml --pairs paired.pt --out runs/s0-align/final.pt
python -m tiangong_rehearsal.tracking.train --method sm --preset body_v5 --unified-config supermimic.yaml --warm-start runs/s0-align/final.pt --iterations 30000 --out runs/s0-sm
python -m tiangong_rehearsal.wam.evaluation.sim_eval --config experiment.yaml --checkpoint runs/wam/step-00001000 --initial-qpos initial.npy --instruction "Hold the standing pose" --steps 100
```

运行验收时，`WAM_WAN_VAE` 和 `WAM_LANGUAGE_MODEL` 可指定本机 Wan 2.2 和 Cosmos-Reason2-2B 的镜像。完整双卡验收使用 `MUJOCO_GL=egl python -m pytest -q tests/wam`。Newton 测试另需该 body_v5 运行的 `visual_020000/rollouts.npz` 与 `checkpoint-020000.pt`，用于核验 pilot 的初始姿态来源。

## 文档

- [重定向](docs/retarget.md)
- [SONIC 跟踪器](docs/tracking.md)
- [SuperMimic 加速 SONIC 方案 v0.1](docs/supermimic_sonic_wam_v0.1.md)
- [第三方代码与资产来源](THIRD_PARTY_NOTICES.md)
