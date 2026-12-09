# 天工 SONIC 跟踪器

从仓库根目录运行 `.venv/bin/python -m tiangong_rehearsal.tracking.train --help`。两种训练方法共用同一个参考窗口、SONIC 策略、Newton 环境和跟踪奖励。`--method sm` 在可微世界模型中展开并更新策略，`--method ppo` 用物理轨迹更新策略。训练配置落在每次运行的 `setup.json`。

## 从哪里读

| 想了解或修改的内容 | 实现 |
| --- | --- |
| 训练顺序、单卡与多卡、评测和存盘时机 | [TrackingRunner.learn](../src/tiangong_rehearsal/tracking/runners/training.py) 和 [RunConfig](../src/tiangong_rehearsal/tracking/config/run.py) |
| 参考窗口和时钟，按 episode 划分的数据，按回报采样的起点 | [50 Hz 参考索引](../src/tiangong_rehearsal/tracking/reference.py) 和 [参考动作库](../src/tiangong_rehearsal/tracking/tasks/reference_bank.py) |
| 人侧、天工两路各自如何编码一个动作，怎样取同一个 token 去控制机器人 | [SONIC 策略](../src/tiangong_rehearsal/tracking/models/sonic.py)、[人手特征](../src/tiangong_rehearsal/tracking/models/hand_features.py) 和 [辅助损失](../src/tiangong_rehearsal/tracking/models/token_losses.py) |
| 世界模型预测哪些量，怎样用物理轨迹训练它 | [状态和观测](../src/tiangong_rehearsal/tracking/tasks/state.py)、[局部增量动力学](../src/tiangong_rehearsal/tracking/models/dynamics.py) 和 [WorldModelLearner](../src/tiangong_rehearsal/tracking/learners/world_model.py) |
| 想象中每一步用什么参考，梯度如何回到两路编码器，哪里遇到跌倒或片段边界 | [ActorCriticPolicyLearner](../src/tiangong_rehearsal/tracking/learners/policy.py) |
| PPO 的物理 rollout、优势、minibatch 和上游损失适配 | [物理采样](../src/tiangong_rehearsal/tracking/runners/collection.py) 和 [SonicPPO](../src/tiangong_rehearsal/tracking/learners/ppo.py) |
| 31 路策略动作和 12 路手指角怎样组合，奖励怎么算 | [天工执行接口](../src/tiangong_rehearsal/tracking/tasks/tiangong.py)、[子步与位置执行器](../src/tiangong_rehearsal/tracking/env.py) 和 [奖励组合](../src/tiangong_rehearsal/tracking/mdp/manager.py) |
| 怎么评测同一段动作，怎么统计指尖、手型、接触和提前终止 | [两路物理回放](../src/tiangong_rehearsal/tracking/runners/evaluation.py) 和 [逐段统计](../src/tiangong_rehearsal/tracking/runners/evaluation_metrics.py) |

## 一次控制和一次训练更新

控制频率为 50 Hz。参考库在当前时刻取未来 10 个样本，相邻样本相隔 0.1 s。本体历史是最近 10 个控制步。天工编码器读关节位置、速度和目标根朝向。人侧编码器读腿部参考、头手观测和相对朝向。两种朝向特征均使用这一步的机器人根姿态。量化模式下两路共用 FSQ，连续模式下使用 tanh。[参考窗口](../src/tiangong_rehearsal/tracking/tasks/reference_bank.py) · [特征与编码](../src/tiangong_rehearsal/tracking/models/sonic.py)

`--preset passthrough_v1` 采用两个 48 维槽，每槽前 32 维用于身体和相机上下文，后 16 维用于该侧手形。旧直通权重仍按 16 + 16 读取。控制解码器读 token 和本体历史，输出身体 29 路和颈部 2 路。运动学解码器从同一 token 还原下一个 20 ms 控制时刻的左右手各 6 个角。手指目标经限幅后走位置执行器，探索噪声只加在 31 路策略动作上。两侧上下文始终参与对齐和循环。人侧按每只手的可见性屏蔽相应监督。训练用头部相机坐标系下左右拇指尖和食指尖的位置误差计分，四点取平均。奖励项 `fingers_camera` 权重为 0.5，高斯尺度为 25 mm。[解码器](../src/tiangong_rehearsal/tracking/models/sonic.py) · [手部损失](../src/tiangong_rehearsal/tracking/models/token_losses.py) · [执行命令](../src/tiangong_rehearsal/tracking/mdp/actions.py)

`--preset body_v1` 只保留天工编码器，对应原版 SONIC 的机器人动作编码器。它读未来 10 帧 29 个身体关节的位置、速度和相对根朝向，输出 2 × 32 维 token，默认与 SONIC 一样用 32 级 FSQ（`--no-fsq` 改回 tanh）。控制解码器读 token 和 10 帧 93 维本体历史，输出 29 路身体动作；运动学解码器只用于重建损失。颈部 2 路和 Revo2 12 路直接执行下一帧参考角，不进 token、不加探索噪声，奖励也不计手指项和颈部关节项。评测只跑天工一路。头和手的编码器与解码器另行训练。[BodyV1 预设](../src/tiangong_rehearsal/tracking/config/presets.py) · [BodySonic](../src/tiangong_rehearsal/tracking/models/sonic.py) · [执行命令](../src/tiangong_rehearsal/tracking/mdp/actions.py) · [启动脚本](../scripts/start_body.sh)

`--preset body_v2` 沿用 `body_v1` 的网络与执行接口，只改奖励和训练流程，针对 `body_v1` 的长时漂移与后期退化：
- **骨盆偏移**：改为有界的 `exp(−d²/0.15²) − 1`。骨盆离开回合起点超过 0.5 m 时按跌倒终止，同样扣 1。
- **新增惩罚**：骨盆水平速度项（尺度 0.1 m/s，权重 1），以及不论是否接触都计入的双踝水平速度与离地高度项（权重 0.5）。
- **上半身和双腕**：拆成粗、细两半，粗的一半在训练早期误差大时提供梯度。
- **critic 观测**：加入航向系下的起点偏移，钳在 0.5 m。
- **学习率**：演员学习率从第 10,000 轮起余弦衰减到 10%。
- **评测**：每次周期评测额外保存 `checkpoint-XXXXXX.pt`。每 2,000 轮另起进程跑一次 1,500 步（30 s）的长时漂移评测，片段与训练、常规评测都不重叠，结果写入 `long-*.json`，W&B 前缀为 `long/`。

[BodyV2 预设](../src/tiangong_rehearsal/tracking/config/presets.py) · [奖励函数](../src/tiangong_rehearsal/tracking/mdp/rewards.py) · [起点偏移](../src/tiangong_rehearsal/tracking/tasks/state.py) · [运行器](../src/tiangong_rehearsal/tracking/runners/training.py)

`--preset body_v3` 在 `body_v2` 上只改奖励。`body_v2` 的策略把右手压在骨盆和腰上作支撑：右前臂与躯干接触帧达 99.7%，右腿外展外旋约 35°。这种姿态在 `body_v2` 下几乎不扣分：自碰代理只穿透 2–5 mm，每秒约扣 0.005；17 轴上半身误差取平均，左臂跟好后右臂误差被稀释；腿部也没有关节项。改动如下：
- **分组关节项**：左腿、右腿各 0.5，腰 0.2，左臂、右臂各 0.4，替换原上半身合并项。参考腿部是固定对称站姿。
- **指尖**：相机系拇指尖、食指尖，每只手 0.5，按手分开计分。
- **粗、细两半**：细的一半为高斯（关节 0.1 rad，指尖 25 mm）。粗的一半改用 Cauchy（关节 0.3 rad，指尖 150 mm），在右臂贴身这类大误差下仍有梯度。
- **自碰**：臂手与躯干代理距离低于 5 mm 即按 `((d − 5 mm)/10 mm)²` 扣分，贴身姿态每秒约扣 0.6。

按 `body_v2` 第 18,000 轮的四段回放复算，新增各项在实际姿态上每秒合计 −0.06 到 0.64，在参考姿态上约 3.0。[BodyV3 预设](../src/tiangong_rehearsal/tracking/config/presets.py)

`--preset body_v4` 继承 `BodyV3`。前 8,000 轮将骨盆漂移终止半径从 1.5 m 按余弦降到 0.5 m。外推扰动在第 1,000 至 6,000 轮从零线性升到原幅值，critic 观测的起点偏移截断在 1.5 m。默认奖励权重与 v3 相同，每秒奖励上限固定为 13。固定片段、长回放和全库评测始终采用课程终值。可用 `--set task.curriculum.drift_limit.finish=4000` 改变收紧的时长。每轮实际参数保存在 `training.jsonl` 的 `curriculum` 字段。[课程预设](../src/tiangong_rehearsal/tracking/config/presets.py) · [课程执行](../src/tiangong_rehearsal/tracking/mdp/curriculum.py)

### 独立头手 tokenizer

监督样本来自 50 Hz 参考库。编码器读取与身体相同的十帧窗口，解码器预测下一控制步的 14 个角并重建窗口。颈部占 8 维，左右手各占 16 维，共 40 维。两侧共用手编码器和解码器，输入有侧别标志，两侧的正关节角都代表屈曲。每个角用两个 32 级 FSQ 坐标表达粗位置和细位置，余下坐标编码窗口运动。关节误差按活动范围归一化。[模型](../src/tiangong_rehearsal/tracking/models/head_hand.py)

训练集使用 7,502,026 个有效窗口，另从正式 eval split 的 8 个常规评测片段取得 2,727 个窗口。建缓存时用 `--exclude-setup` 排除了历史 v3 开发评测和长评测预留的训练源。遮挡时参考关节角仍可运动。连续两帧被遮挡的 208,681 个单手转移中，10,123 个姿态保持不变。下一步手角损失要求该手当前帧和目标帧均可见，窗口重建按每一帧的可见性计分。[数据选择](../src/tiangong_rehearsal/tracking/head_hand/data.py) · [训练与指标](../src/tiangong_rehearsal/tracking/head_hand/train.py)

| 留出集方法 | 关节角平均 / P95（°） | 掌系指尖平均 / P95（mm） |
| --- | ---: | ---: |
| 保持当前参考 | 0.291 / 1.212 | 0.673 / 2.413 |
| 线性外推 | 0.041 / 0.170 | 0.104 / 0.408 |
| 连续 token | 0.030 / 0.122 | 0.081 / 0.350 |
| 32 级 FSQ | 0.039 / 0.127 | 0.096 / 0.356 |

这组结果衡量下一帧参考预测。每个关节、每只手的拇指尖和食指尖的样本数与分位数保存在运行目录的 `metrics.json`。训练曲线保存在 W&B 项目 `tiangong-rehearsal` 的 `head_hand` 组。

### 头手命令与闭环测量

身体动作模式可通过 `task.action.head_hand` 选择 `reference` 或 `decoder`。解码模式从 `head_hand_checkpoint` 加载冻结的 40 维 tokenizer，按颈部、左手、右手的顺序执行 14 路限幅目标。物理采样、想象展开和评测使用相同的命令。训练设置记录权重的 SHA-256。[命令生成](../src/tiangong_rehearsal/tracking/tasks/tiangong.py)

`task.servo.neck` 和 `task.servo.hand` 配置位置增益、阻尼、速率上限（rad/s）、保持周期（控制步）和延时范围（5 ms 子步，含两端）。颈部默认增益 20/1，手为 8/0.15，沿用资产中的模拟值。默认每 20 ms 刷新目标，额外延时为零，速率不限。启用保持后只在刷新步改变目标，每次变化不超过 `rate_limit × 0.02`。限幅和保持后的命令通过延时队列进入 PD。[伺服配置](../src/tiangong_rehearsal/tracking/config/servo.py) · [执行器](../src/tiangong_rehearsal/tracking/env.py)

使用 v3 第 2,000 轮权重，从正式 eval split 固定抽取 32 个片段，每段最多 12 s，指标覆盖各自首次跌倒前的轨迹。角度是每帧组内平均绝对误差。相机系指尖按左右拇指和食指四点取平均。正滞后表示实测角落后于参考，互相关分辨率为 20 ms。

| 指令与模拟设置 | 颈 / 左手 / 右手滞后（ms） | 颈、左、右角误差平均 / P95（°） | 指尖平均 / P95（mm） | 手臂 / 颈 / 手指替换量均值（mm） |
| --- | --- | --- | --- | --- |
| 参考，默认伺服 | 40 / 0 / 0 | 0.14/0.42、0.20/0.57、0.21/0.57 | 205.7 / 378.7 | 205.5 / 1.77 / 0.41 |
| 解码，默认伺服 | 40 / 0 / 0 | 0.15/0.43、0.22/0.65、0.23/0.64 | 203.3 / 356.8 | 203.1 / 1.82 / 0.45 |
| 解码，限速、10 ms 延时 | 40 / 40 / 40 | 0.17/0.52、0.61/2.53、0.61/2.24 | 211.2 / 339.6 | 211.0 / 2.04 / 1.21 |
| 解码，半速、20 ms 延时、隔步更新 | 60 / 160 / 180 | 0.21/0.69、2.55/10.35、2.81/10.73 | 211.8 / 366.1 | 211.6 / 2.64 / 4.87 |

两组敏感性实验取资产中的颈和手模拟速度上限 7.645 和 2.2685 rad/s，以及这两者的一半。分解先把参考手形放到实际腕上，再相对实际躯干替换成参考颈姿，最后对齐到参考臂姿。三段**向量**之和等于总误差向量。表中分别给出各段长度的均值。默认解码下，同时替换颈和手指使指尖改变 1.97 mm，原误差为 203.3 mm。这批片段的直接几何误差主要来自手臂相对躯干的跟踪；身体策略看到头手状态后的收益仍需训练对照测量。实机需测量颈与左右 Revo2 的 PD 响应、速度与饱和、命令更新/保持周期，以及单向延时及其抖动。[误差分解与滞后](../src/tiangong_rehearsal/tracking/head_hand/measurement.py)

### 身体策略读取头、手的状态

`body_v5` 的身体控制器读取 64 维身体 FSQ、十帧 93 维身体本体状态，以及当前帧头手的 14 个相对中立位角度和 14 个缩放角速度，共 1,022 维，输出 29 路身体动作。每个控制步，手指跟踪下一帧参考角，颈部从该帧再预览 40 ms。训练和部署共用这条取帧规则。[控制器](../src/tiangong_rehearsal/tracking/models/sonic.py) · [伺服目标](../src/tiangong_rehearsal/tracking/mdp/actions.py)

参考中的两只脚底距地面均在 25 mm 内且脚踝速度均不超过 0.12 m/s 时，`body_v5` 追踪横向重心、离地较高的脚以及左右髋、膝、踝的俯仰角差（允许 3° 偏差），并通过 `max_cost=1.0` 的有界 tanh 惩罚（权重 0.5）避免双足约束压倒上肢跟踪；同时为相机系指尖增设三尺度奖励（20 mm 高斯 + 60 mm / 250 mm Cauchy，总权重 3.0），并将双腕位置/朝向、双臂关节及躯干朝向的粗项改为重尾 Cauchy 且提高上肢权重（每秒正向奖励上限 16.8），消除大误差下的高斯梯度消失陷阱。评估用四个物理子步累积的左右脚地面法向冲量计算承重占比，同时记录弱侧低于 10% 的帧占比和腿部角差误差。用 `TIANGONG_TRACKING_CORPUS` 指定包含 `motion/` 与 `S3/index.json` 的数据目录，实际索引路径和哈希会写入 `setup.json`。

训练默认从零初始化身体策略、critic 和世界模型。热启动可使用相同网络宽度的 v3 或旧版 v5。v3 初始化新增的 28 列为零，旧版 v5 保留身体列和最近一帧头手实测列。课程按本阶段迭代数计时，前 3,000 轮把漂移上限从 1.0 m 收紧到 0.5 m，推力从 0.5 倍线性升至原值。[预设](../src/tiangong_rehearsal/tracking/config/presets.py) · [检查点](../src/tiangong_rehearsal/tracking/runners/checkpoints.py)

在 v3 第 2,000 轮检查点抽取 48 段共 2,304 个窗口，旧身体编码器只输出一个 token。量化前的绝对值范围为 11.3 到 34.3，浮点数下直接对饱和的 tanh 反传会得到零。v5 身体编码器沿用 FSQ 库的前向输出，反传用等价的指数公式计算 tanh 导数。该计算保留微小梯度，旧检查点上不同动作能否重新得到不同 token 仍需另行实测。[量化计算](../src/tiangong_rehearsal/tracking/models/sonic.py)

SuperMimic 先将物理转移写入回放，再用连续 8 个状态拟合 7 次转移。策略从回放的起点展开 32 步，每一步都从预测状态构造朝向特征和本体历史。当前控制步的 4 个延时子步目标进入动力学。演员目标用存活概率和 critic 的末态值，critic 用有参考支持的时间步拟合 GAE 目标。PPO 每轮采集 24 步，调用 SONIC 发布版的回报、损失和 KL 调度。[动力学学习](../src/tiangong_rehearsal/tracking/learners/world_model.py) · [策略学习](../src/tiangong_rehearsal/tracking/learners/policy.py) · [PPO](../src/tiangong_rehearsal/tracking/learners/ppo.py)

## 校准、回放与运维入口

| 用途 | 命令或文件 |
| --- | --- |
| 测头手闭环滞后和误差分解 | `python -m tiangong_rehearsal.tracking.evaluate_corpus --run runs/tracking/body_v3_eval/model --out /tmp/hh_eval --head-hand decoder:data/tracking/head_hand/tokenizer_v1/head_hand.pt --roles eval_split --sample 32 --max-seconds 12 --gpus 1`，可追加 `--set task.servo.hand.rate_limit=2.2685` |
| 离线训练头手 token 并对比基线 | `python -m tiangong_rehearsal.tracking.head_hand.train --out data/tracking/head_hand/tokenizer_v1 --exclude-setup runs/tracking/body_v3_eval/model/setup.json` |
| 从零训练带头手条件的身体策略 | `python -m tiangong_rehearsal.tracking.train --preset body_v5 --method sm --out runs/tracking/v5`。 |
| 训练身体课程 | `python -m tiangong_rehearsal.tracking.train --preset body_v4 --method sm --out runs/tracking/v4` |
| 构建参考缓存、拟合并确认手角 | `python -m tiangong_rehearsal.tracking.calibration.data`、`python -m tiangong_rehearsal.tracking.calibration.hands --help` |
| 训练前软硬件检查、生成服务器传输清单 | `bash scripts/server_check.sh --help`、`python -m tiangong_rehearsal.tracking.tools.prepare_server --help` |
| 导出物理轨迹、回看整机和手形、画回报曲线 | `python -m tiangong_rehearsal.tracking.capture43`、`python -m tiangong_rehearsal.tracking.visualization.policy`、`python -m tiangong_rehearsal.tracking.visualization.hands`、`python -m tiangong_rehearsal.tracking.visualization.rewards` |
| 录制整库或抽样片段、在一个窗口里逐条翻看 | `capture43 --corpus --out <目录>`（`--roles`、`--sample`、`--max-seconds`）；`visualization.policy --capture <文件或目录> view --sort tip`，PgDn/PgUp 切换 |
| 手在连续有效段的执行情况 | `python -m tiangong_rehearsal.tracking.tools.hand_eval`、`python -m tiangong_rehearsal.tracking.tools.hand_stats` |
| 训练曲线同步到 W&B | `--wandb-project`、`--wandb-group`、`--wandb-name`，实现见 [W&B 记录](../src/tiangong_rehearsal/tracking/runners/wandb_log.py) |
| 扩展清单与独立重复 | `python -m tiangong_rehearsal.tracking.runners.repeatability --help`、`python -m tiangong_rehearsal.tracking.evaluate43 --help` |

H20Z 开发启动脚本载入确认过的连续手角权重和预设，在训练集预留的开发片段看曲线。正式配对用同一份 `--eval-panel runs/tracking/preflight_v1/panel.json`，周期评测另开进程，权重从头初始化。运行源码、数据与设置指纹保存在各自输出目录。[开发启动脚本](../scripts/start_passthrough.sh)

## 和上游的对应关系

| 天工实现 | 对应的上游实现 | 工程上的选择 |
| --- | --- | --- |
| [双路 token 策略](../src/tiangong_rehearsal/tracking/models/sonic.py) 和 [损失](../src/tiangong_rehearsal/tracking/models/token_losses.py) | SONIC [UniversalTokenModule](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/modules/universal_token_modules.py)、[发布网络](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/universal_token/all_mlp_v1.yaml)、[token losses](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/losses/token_losses.py) | 直接使用上游 BaseModule 与 FSQ 库。天工的参考布局、可见性监督和手指解码在本仓库定义。 |
| [SonicPPO](../src/tiangong_rehearsal/tracking/learners/ppo.py) | SONIC [TRLAuxLossPPOTrainer](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/trainer/ppo_trainer_aux_loss.py) | 继承上游 trainer，负责将 Newton 的 rollout 整理成其 minibatch。 |
| [世界模型](../src/tiangong_rehearsal/tracking/models/dynamics.py)、[世界模型 learner](../src/tiangong_rehearsal/tracking/learners/world_model.py)、[策略 learner](../src/tiangong_rehearsal/tracking/learners/policy.py) 和 [运行器](../src/tiangong_rehearsal/tracking/runners/training.py) | 官方 SuperMimic [models](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py)、[WM learner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py)、[policy learner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py)、[runner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py) | 按模型、监督学习和想象策略更新分工。优化器复用官方实现，43 路帧内增量、延时、参考段边界和两路监督适配天工。 |
| [资产](../src/tiangong_rehearsal/tracking/asset.py)、[Newton 后端](../src/tiangong_rehearsal/tracking/env.py) 和 [物理随机化](../src/tiangong_rehearsal/tracking/tasks/domain_randomization.py) | DEX [系统辨识](../assets/robots/dex/dex_identified.json) 和 IsaacLab 快照 | 使用已辨识的 29 路身体参数和浮动基座，补充颈部与 Revo2。 |

## 入口与检查点

训练通过 `--preset` 选择任务，`--method sm` 或 `--method ppo` 选择学习器。`BodyV2` 继承 `BodyV1` 的身体动作接口，`BodyV3` 再继承 `BodyV2` 的终止条件和 critic 观测。`PassthroughV1` 继承 `BodyV1`，使用 31 路策略动作和 12 路手角解码。省略预设会选择基础直通配置。要使用全宽网络、32 维上下文和已校准的手角设置，显式选择 `passthrough_v1`。[预设定义](../src/tiangong_rehearsal/tracking/config/presets.py)

```bash
.venv/bin/python -m tiangong_rehearsal.tracking.train --method sm --preset body_v3 --out runs/tracking/v3_override \
    --set task.rewards.right_arm.weight=0.6 --set task.terminations.drift_limit=1.0

.venv/bin/python -m tiangong_rehearsal.tracking.train --method sm --preset passthrough_v1 --out runs/tracking/hand_tracking \
    --codec data/tracking/preflight_v1/codec/weights.pt --codec-splits data/tracking/hand_passthrough/reference_cache/manifest.json
```

`--set` 可以重复，右侧按 JSON 解析。每个奖励项都有函数、权重和参数，指尖距离尺度可用 `--set task.rewards.fingers_camera.params.scale=0.025` 指定，单位为米。奖励上限是所有正向项权重之和。`body_v1`、`body_v2`、`body_v3`、`passthrough_v1` 的每秒上限依次为 10、11、13 和 10.5。[命令行](../src/tiangong_rehearsal/tracking/runners/config.py) · [奖励管理器](../src/tiangong_rehearsal/tracking/mdp/manager.py)

每个运行的 `setup.json` 在 `config` 下保存 `schema: 2`、`task_preset`、解析后的 `task` 和 `algo`、`data`、`eval`、`log` 四组设置。回放按已保存的奖励、观测、动作和终止配置重建任务，奖励函数名通过注册表解析。旧版扁平配置中的 `body` 和 `passthrough` 实验可直接回放。`code_sha256` 记录训练子包的源码指纹。[配置读写](../src/tiangong_rehearsal/tracking/config/load.py)

固定片段回放使用 `python -m tiangong_rehearsal.tracking.evaluate43`。`--warm-start` 恢复策略、critic 和动力学权重，迭代数按累计轮次计算，优化器和经验回放重新建立。[检查点读写](../src/tiangong_rehearsal/tracking/runners/checkpoints.py)

### 全动作库闭环评测

```bash
.venv/bin/python -m tiangong_rehearsal.tracking.evaluate_corpus --run <运行目录> --out <输出目录> --gpus 0 1
```

默认选周期评测平均回报最高、且权重仍在磁盘上的检查点（`checkpoint-XXXXXX.pt`），也可用 `--checkpoint` 指定。按运行配置重建训练、周期评测和长时评测所用的源 episode，其余片段记为 `eval_split` 或 `unused`。索引中每个至少有一个控制步的连续片段都从首帧闭环运行，直到参考结束或跌倒。骨盆漂移只记录、不终止，因此带漂移终止训练的运行可以和旧运行直接比较。`--roles` 限定片段类别，`--max-seconds` 截断长片段，`--sample` 抽取固定种子的子集用于快速检查。

输出三份文件：`spans.csv` 每段一行，记录终止、路径长度、直线度、起点 50 mm 内帧占比，以及各指标的均值和 P95；`summary.json` 按类别给出逐帧均值、P50 和 P95，以及 5–300 s 各时刻的漂移分位数；`drift.png` 是漂移随时间的曲线。身体位置误差取 14 个连杆，分世界系和各自骨盆系两种；双腕误差在各自头部相机系中计算。[全库评测](../src/tiangong_rehearsal/tracking/evaluate_corpus.py)
