# 用 SuperMimic 训练 SONIC 天工全身执行器

方案 v0.1 · 第四版 · 2026-12-03 · 天工 3.0 / Revo2

### 2026-12-04 正式训练前的修订

新实验通过 `--preset passthrough_v1` 同时选择手部直通、retarget 手特征、全尺寸网络、手角监督权重 1000、世界系身体位置权重 1 和首跌惩罚 1。身体与相机共用 64 维上下文，双手另占 32 维。旧直通权重对应 32 维上下文加 32 维手形，回放按其原始布局和奖励读取。新旧动作容量对身体跟踪质量的影响待等预算消融。[运行配置](../src/tiangong_rehearsal/tracking/runners/config.py)

### 2026-12-04 手部直通实验增订

本次 H20Z 开发实验中，机器人有 43 个位置驱动，策略输出 31 路身体和颈部动作。当前 token 的共享运动学解码器单独输出下一个 20 ms 控制步的双手角度，经硬限位和同一个子步延时队列送到 12 个位置执行器。训练对两路编码器分别监督手形。控制解码器的十帧本体历史每帧 99 维，包含身体和颈部的角度、角速度和上一动作。人手观测使用每侧 21 点和可见位。H20Z 的启动门槛是两个编码器在源 episode 独立的确认片段上均达到 0.02 rad 的手角重建 RMSE。正式训练预算、遮挡分层、实测角和 SDK 坐标换算见手部直通实验报告。

**本轮要回答的问题是，同一个 SONIC 策略在同一个天工物理环境中达到同等闭环跟踪质量，用可微世界模型训练比用 PPO 快多少。** 主结果是三个配对种子的首次确认墙钟时间、逐种子加速比和达标情况。可微世界模型预测机器人状态，Human-1M 提供跟踪参考。43 路控制的质量、耗时和加速比均**待测**。

身体与手部共用 50 Hz 的目标时钟。控制器在时刻 `t` 发命令，身体、双腕和手部的闭环误差都将执行一步后的状态与 `t + 20 ms` 的参考比较。手部解码头也以这个时间戳的 12 个参考手角为监督。天工编码器按 100 ms 间隔读取的 10 帧是参考上下文，控制步长仍为 20 ms。

H20Z 开发实验的固定 8 段各跑 2.5 s，用于快速比较检查点。身体跟踪质量另用全部留出连续有效段评估，每段只在起点复位一次。同时报告走到片段结尾的比例，以及在参考够长的片段中持续 2.5、5、10 s 的比例。两个编码器和各检查点共用源、起点和延时抽样。

### 2026-12-04 站位、手臂位置与终止奖励

H20Z 在旧奖励第 5,000 轮封存权重。接续阶段从相同策略、critic、动力学和归一化统计开始，总预算仍为 30,000 轮。两个阶段分别记录训练曲线。物理奖励新增七个连杆的位置跟踪，使用复位时对齐的参考世界系。躯干和双踝占 0.5，双肘和双腕占 0.5。逐点得分为 `1 / (1 + ‖Δp‖² / 0.20²)`，组内取均值。世界位置仅用于计算奖励。原有按当前根 XY 和偏航对齐的 14 连杆项继续用于衡量姿态。20 cm 半分尺度和两组的权重为本次开发设定。

骨盆高度偏差超过 0.25 m 或竖直方向分量差超过 0.8 时，物理回合结束并一次扣 1.0 分。健康状态到达参考结尾时该项为 0。物理 PPO 和模型 critic 使用硬终止事件。想象中的策略目标使用首个失败事件的期望代价，每一步条件失败概率乘以此前累计存活概率。报告同时记录固定源的物理持续时间和各奖励分项。

### 第四版本机冒烟增订

- 默认采用官方带 critic 的 SuperMimic。纯 BPTT 保留为开发集备选。正式计时前锁定变体，记录依据。
- 自碰奖励统一使用胶囊体和球体的可微有符号间距，在已知姿态上对照网格。求解器接触冲量只进评测。
- 本机和服务器共用仓库根目录的 uv 项目。正式配对计时只在独占的 lab2／3／4 同构 A800 上进行。

### 第四版修订说明

- 策略架构、FSQ、运动学解码器及辅助损失采用 SONIC 发布配置。动力学拟合、回放采样和策略反向传播采用官方 SuperMimic，核对版本为 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`。DEX 包提供物理后端、天工资产、身体辨识和随机化实现。两条计时路线均从零初始化。[SONIC 发布入口 L6][s-release] · [官方采集与双 learner 更新 L600][m-loop]
- 恢复每个控制步滚动编码的 SONIC 接口。两路编码器均可使用当前机器人与参考根的相对朝向。骨盆 XY 历史、站位误差和全局位置退出模型输入。保留以起始骨盆为原点的 XY 漂移 P95 ≤50 mm 监测线。
- 首轮数据限于已交付的 Human-1M 站姿操作。DEX 的 100k checkpoint 只供可选 29 路工程回归。WAM、按组 token、双组前瞻和预览适配器移至第 7 节，完成本轮计时所需的输入只有动作参考、物理转移和本体观测。

### 运行环境

根目录 `pyproject.toml` 与 `uv.lock` 统一解析，使用 PyTorch cu128 索引的 `torch==2.11.0+cu128`。保留 DEX 实际 IsaacLab 源码快照（基础提交 `46d6cc3`）和 Newton 提交 `71eeba1`，DEX 的 `uv.lock` 只属于历史归档。Warp、MuJoCo 和 MuJoCo-Warp 优先使用归档版本 1.17.0、3.15.0、3.15.0，逐机运行结果见步骤报告。本机 RTX 5090 用于冒烟，Humanoid-post-train 的 H20Z 用于开发、连续标定和消融。正式计时要求 Hi-CVPR-lab2／3／4 的 A800 可独占，三台 `uv pip freeze` 逐包比对为空。服务器迁移前确认 GPU 时段、数据与日志挂载点、驱动兼容库和环境清单。

## 1. 数据与控制时钟

本批 3,596 个完整 episode 共 100.000 h，筛选后留下 8,510 段、83.524 h，通过动作门槛的参考共 53.735 h。其中训练 46.833 h、留出 6.901 h，均为原报告按 30 Hz 计的时长。训练与留出沿用采集者／场景分组。下肢采用各段 `qpos` 里的站姿参考，浮动基座和双腿在仿真中自由响应上身动作。43 个驱动为腿 12、腰 3、臂 14、颈 2、手 12。按关节名从完整 `qpos` 组装，另存的 29 维 `action_qpos_rad` 只覆盖腰、臂和手。[输出字段 L125][r-export] · [Revo2 驱动表 L79][r-fingers]

物理控制频率 50 Hz，每 20 ms 发一次命令，Newton 执行 4 个 5 ms 子步。**每个控制步重新计算 token**。SONIC 参考窗口取 `t + k × 0.1 s`，`k = 0,…,9`。首个样本是当前参考，末个在 0.9 s 后。10 帧本体历史则取最近 10 个控制时刻。按 `timestamp_ns` 对齐位置、关节和旋转，在采集时间上计算关节速度。两侧共用同段连续 `robot_action_ok` 有效区间，从窗口起点到最远支持帧均有效才进入计时清单，切段、坏帧和插值边界不得跨越。每次想象展开也按有效剩余长度截断。新窗口数与覆盖时长**待测**。第三版的 48 源帧统计属于上层规划。[SONIC 参考采样 L48][s-time] · [从零偏移构造窗口 L360][s-offset] · [本体历史 L30][s-history]

## 2. SONIC 组件与天工接口

下表给出逐项移植关系。SONIC 源码路径以 `GR00T-WholeBodyControl/gear_sonic/` 为根，行号取本机 `1e1ec4f` 工作副本。发布实验以 `sonic_release.yaml` 的覆盖项为准。

| 组件 | 来源 | 源码路径与天工接口 |
| --- | --- | --- |
| 天工编码器 | SONIC G1 + 新写 43 路输入 | [sonic_release.yaml L87][s-g1]、[encoders/g1_mf_mlp.yaml L2][s-g1-mlp]、[mdp/commands.py L911][s-q]、[同文件 L1964][s-rel]。每个参考时刻输入 43 个关节角、43 个角速度及 `6D(R_B(t)ᵀ R_Bref(t+kΔ))`。`B` 是当前机器人骨盆，6D 取相对旋转矩阵前两列，保留横滚和俯仰。 |
| 人侧编码器 | SONIC teleop + 新写 Human-1M 观测 | [sonic_release.yaml L90][s-human]、[encoders/teleop_mlp.yaml L2][s-tele-mlp]、[mdp/observations.py L1348][s-3pt]、[同文件 L1430][s-3rot]。原版读未来下肢、当前头腕三点的参考根局部位姿、当前参考根相对机器人朝向。天工保留站姿腿参考窗口和相对根朝向，当前观测采用人相机位姿、双手各 21 个关键点和每侧可见位。 |
| SMPL 编码器 | SONIC SMPL | [sonic_release.yaml L98][s-smpl]、[encoders/smpl_mlp.yaml L2][s-smpl-mlp]。原版需要全身 SMPL 关节、根朝向和配套腕部参考。此批 Human-1M 导出头部相机与双手，缺少全身 SMPL 监督，首轮只启用天工和人侧两个编码器。数据字段 L235 |
| 共享 FSQ | SONIC | [universal_token/all_mlp_v1.yaml L30][s-fsq-cfg]、[trl/modules/universal_token_modules.py L231][s-fsq-dim]、[同文件 L691][s-quant]、[quantizers/fsq.yaml L1][s-fsq-impl]。两路共用 `vector_quantize_pytorch.FSQ`。SONIC 原版每步 2 槽 × 32 维。天工直通预设每槽 32 维身体和相机上下文，另有对应一只手的 16 维，共 96 维，每维量化为 32 级。旧直通布局每槽 16 + 16。 |
| 共享控制解码器 | SONIC `g1_dyn` + 新写动作映射 | [decoders/g1_dyn_mlp.yaml L2][s-dyn]、[policy/local_dir_hist.yaml L4][s-prop]、[sonic_release.yaml L30][s-history]。展平后的 token 加 10 帧本体历史，输出身体与颈部 31 路策略动作。身体沿用 DEX 映射，颈部使用中点与半行程。本体历史每帧 99 维，含机体系重力、基座角速度、31 路关节位置、速度与上一动作。同一个解码器执行两种模态。 |
| 运动学解码器与重建 | SONIC `g1_kin` | [decoders/g1_kin_mf_mlp.yaml L2][s-kin]、[sonic_release.yaml L105][s-kin-out]、[trl/losses/token_losses.py L540][s-recon]。仅以 token 重建天工参考窗口的 `q、q̇、相对根朝向`，与控制解码器共享编码。额外的共享手形解码头每侧只读对应 16 维，输出下一控制步 6 个位置目标。 |
| 跟踪奖励 | DEX 包 + 新写相机、指尖与自碰项 | SONIC 的发布任务选择见 [sonic_release.yaml L18][s-reward]。本轮两种训练器都采用 DEX robot.py L29 的 14 个身体点和 mdp.py L110 的跟踪形式，按第 3 节增加操作目标。 |

**人侧坐标约定。** `T_W←C` 取 `human_camera_world`，已应用该段的刚体变换 `G`。相机姿态输入为 `T_Bref←C = inverse(T_W←Bref) · T_W←C` 的平移与 6D 朝向，原点和轴取同帧参考骨盆。每只手取 `hands_human_camera` 的腕点 0 的位置和其余 20 点相对腕点的坐标（米，光学系 x 右、y 下、z 前）。指尖闭环评测取索引 4、8。当前参考根朝向项使用 `R_B(t)ᵀ R_Bref(t)`。站姿腿参考来自 retarget，人体输入无需未测量的腿部姿态。两条支路的本体、参考和坐标变换共享同一控制时刻。[SONIC 当前相对朝向 L959][s-rel-current]

手侧可见需满足 `hands_valid & hands_fit_valid`、关键点有限且极差大于 1e-7，缺测侧输入占位值。对齐与循环 MSE 每样本按有效标量数归一化，分母为 `64 + 16 × 可见手数`。上下文在双手遮挡时仍受监督，人侧重建只截断被遮挡手形的梯度。天工分支的运动学与手角监督覆盖双手。两路的机器人监督都取已交付的最终插值、平滑后的参考和 FK。人体原始观测误差只计可见侧，遮挡侧另报对最终机器人参考的误差。两路都可编码的同一窗口、同一机器人状态才用于成对对齐。动态根朝向随机器人状态变化，同一段仅凭参考文件无法确定唯一的闭环 token。[掩码来源 L125][r-export] · [补全与平滑 L276][r-occlusion]

SONIC 源码标明旧版 `command_multi_future_nonflat` 有时间维展平顺序问题。天工适配按时间对齐拼接每行 `(q, q̇)`，用逐帧有不同数值的单关节参考核对采样、重建和解码的次序，两条训练路线共用同一实现。[原布局说明 L72][s-layout]

### 辅助损失

两种训练器使用同一套辅助损失。记 `h_R、h_H` 为量化前的天工与人侧潜变量，`z` 为送入解码器的表示，`X_R` 为天工参考窗口，`K` 为共享运动学解码器。前三项系数取 SONIC 发布组合，直通手角另受监督。[发布权重 L11][s-coef] · [PPO 汇总辅助损失 L143][s-aux-sum]

| 项 | 系数 | 定义和梯度 |
| --- | ---: | --- |
| 运动学重建 | 0.01 | `MSE(K(z), X_R)`。按有效帧和元素归一化，任一可用模态都可重建同一机器人参考。[G1ReconLoss L540][s-recon] · [掩码归一化 L513][s-mask-recon] |
| 天工／人侧对齐 | 1.0 | 在同一配对样本上计算 `MSE(h_R, h_H)`。两侧均接收梯度。无配对时该项为零。官方 SuperMimic 的单向锚点 BC 在本轮关闭。[G1TeleopLatentLoss L692][s-align] · [MultiEncoderAE 原始 BC L205][m-bc] |
| 人侧 → 天工 → 天工潜变量的循环 | 1.0 | 发布版的循环为 SMPL token → G1 运动学解码 → G1 重新编码，取重新编码的预量化表示与成对原始 G1 潜变量的 MSE。首轮**新写人侧对应路径**，即 `MSE(E_R(K(z_H)), h_R)`，`E_R` 此处返回预量化值。只在有配对的样本启用，梯度规则沿用发布版普通 MSE loss。原版依赖 SMPL 的其他成对项停用。[重编码 L1003][s-cycle-path] · [ReencodedSmplG1LatentLoss L786][s-cycle] |
| 下一控制步的直通手角 | 1000 | 天工侧双手各六角均计入，人侧每只手需在发令与目标时刻都可见。两分支各权重 0.5。 |

## 3. 两种训练器共用的天工物理任务

| 工程项 | 本轮配置与核验 |
| --- | --- |
| 资产与伺服 | 复用 DEX IsaacLab 的 Newton / MuJoCo-Warp 后端与天工浮动基座资产。原资产固定了头和手。解锁 2 路颈部并换为双 Revo2，每手 6 个驱动、5 个远端随动。29 路身体从 `dex_identified.json` 按名称读取刚度、阻尼、电枢惯量、摩擦、力矩和速度上限。颈手辨识、腕部负载和相机外参**待测**。两侧先核对相同命令的伺服响应、指尖和相机 FK。[资产来源 L2][d-asset] · [辨识表 L37][d-id] · [耦合与限位 L83][r-coupling] · [颈部约定 L3][r-neck] |
| 随机化 | 两侧共用 `gmt` 的有效接触摩擦 0.3–1.6、骨盆质心偏置 x ±0.025 m 和 y/z ±0.05 m、身体关节零偏 ±0.01 rad、踝 Kp/Kd 缩放 0.75–1.25、推扰间隔 1–3 s。以求解器读回参数验证生效。采样及施加 L37 |
| 延时 | 沿用 DEX 的按物理子步排队设计。包内辨识记录把延时随机化列为 `not_imported`，实际队列需在天工适配中补接。本机 DVT 工程副本的指纹与辨识记录不同。该副本给腿／脚 3–4 子步，腰／臂 1–2 子步，按本轮子步折算为 15–20 ms 和 5–10 ms，只作仿真先验。颈、手、观测链和实机延时分布**待测**。在回放中同时记录发令、各子步生效命令和带时间戳的观测。想象展开恢复同一队列及其历史，动力学读取队列给出的有效命令，延时只施加一次。每次 reset 清空上段状态。[归档来源指纹 L2][d-hash] · [归档缺项 L329][d-no-delay] |
| 身体与头手跟踪 | 保留 14 点（骨盆、躯干、双侧髋／膝／踝、肩／肘／腕）的相对位置、姿态与速度跟踪，保留动作变化及软限位代价。两侧共同加入相机位置和完整朝向误差、双手拇食指尖的机器人相机系误差。相机位置比较各自骨盆系内的光心，完整朝向在同一段对齐的坐标系比较。指尖计算 `R_Cᵀ(p_tip−p_C)`，以最终机器人参考 FK 为共同目标，人体标签误差另列。新增项的权重和尺度**待测**，在训练集内开发并在计时前共同锁定。身体点 L29 |
| 自身碰撞 | 归档默认关闭自碰。本轮对 PD、连续、PPO、SuperMimic 启用相同几何和碰撞对，覆盖前臂／手与躯干，排除相邻连接件。用胶囊体／球体近似相应部位，共享奖励按代理间的有符号间距 `d` 计算 `max(0, −d)²`。物理与想象共同调用同一可微实现。对已知分离、已知接触的姿态分别测 `d` 与同对网格有符号间距，报告两组误差、单位与符号吻合情况。求解器法向冲量仅用于物理评测，控制周期内任一子步出现正法向冲量就标为接触帧，分列接触率、峰值冲量与接触／无接触指尖 P95。5a000d 的参考几何间隙 <20 mm 占保留帧 48.00%，实际自碰比例**待测**。自碰默认值 L63 |

**位置输入约束。** 编码器、控制解码器、PPO critic 和动力学网络均只接收局部特征。移除 DEX 的骨盆 XY 历史、站位锚点差及对应噪声。动力学可用离地高度，模拟器和想象积分器在内部保存根位姿以计算 FK、支撑和漂移。身体跟踪按根重锚定，去掉 DEX 的全局根平移奖励中的 XY 分量，保留高度与姿态。令 `d = ‖p_B,xy(t) − p_B,xy(0)‖`（米）。新预设的漂移奖励率取 `1 − √(1 + (d / 0.10)²)`，与其他奖励率一起乘 0.02 s。远处仍有向起点的梯度。单列漂移 P95 与原 50 mm 监测线。联合平移场景、根与参考后，两路编码器、策略和动力学网络的输入应相同。[SONIC 本体输入 L4][s-prop]

## 4. 官方 SuperMimic 如何训练 SONIC

1. **采集转移。** 确定性 SONIC 执行器在同一 IsaacLab 环境跟踪 Human-1M。物理采集时在归一化动作上加零均值高斯探索噪声，再限幅、经过延时队列并执行。想象中的策略及闭环评测使用确定性输出。官方 `5fb9229` 的 runner 直接将 actor 输出传给环境，显式加噪声的实现可见 DEX，后者默认标准差 0.1，43 路适用值**待测**。回放同时保存状态、发出及生效动作、随机化上下文、参考时刻、历史和终止类型。[官方采集 L535][m-collect] · [官方回放 L322][m-buffer]
2. **拟合局部动力学。** 以官方 `Dynamics` 和 `WorldModelLearner` 为算法接口，移植 DEX 的帧内局部增量。状态记作 `(p,R,v,ω,q,q̇)`。`H` 为当前骨盆的纯偏航旋转，输出依次为 `HᵀΔp、log(RᵀR′)、RᵀΔv、RᵀΔω、Δq、Δq̇`，按相同坐标规则积分。`q、q̇` 各 43 路，共 `4×3 + 2×43 = 98` 个增量。Revo2 每个远端的角和角速度分别从其驱动角、速度按模型耦合系数导出，仅参加 FK 和碰撞几何。动力学监督来自物理转移。`WorldModelLearnerCfg.horizon=8` 表示连续 8 个回放时刻，官方 `_rollout` 对其中 7 个相邻转移计损，窗口不得跨 reset。[官方 Dynamics L46][m-dynamics] · [官方窗口 L25][m-wm] · [窗口计损 L152][m-wm-pairs] · [随动 FK L101][r-follow]
3. **展开策略并保留梯度。** 默认选用官方 runner 的 `ActorCriticPolicyLearner`，用 critic 估计想象末态价值，并以 GAE 回报拟合 critic。`horizon=32`，对应 50 Hz 下 0.64 s。每轮先更新世界模型，再冻结其参数，从物理回放的起点及历史展开。步 `j` 用预测的骨盆姿态重算两路相对根朝向，用预测的关节、角速度、重力与上一动作更新本体历史，观测延时从预测历史取样。人手和参考轨迹按数据时钟取值。依次经过 `编码器 → tanh 或 FSQ → 共享解码器 → 子步延时 → Dynamics → FK、奖励及下一步观测`。保持状态和动作上的计算图，冻结只作用于动力学参数。FSQ 前向用离散等级还原的值，反向对舍入用直通估计（STE）。验证后步损失对早步动作与两路编码器均有有限、非零梯度，并检查单步与多步预测的指尖、头和支撑误差。[runner 变体选择 L79][m-choose] · [BPTT 默认 L22][m-bptt] · [冻结与回报 L83][m-freeze] · [预测状态更新观测 L89][m-env] · [逐步重建目标 L163][m-goal] · [SONIC 量化输出 L694][s-forward-quant]
4. **重置和优化。** 采用官方 `return` 重置采样，在训练动作时间轴分箱，结合均匀探索、低回报聚焦与历史难例保留。区分跌倒、片段结束与超时。想象回报按 `alive₀=1`、`aliveⱼ₊₁=aliveⱼ(1−p_term,j)` 累积，辅助损失按其配对和观测掩码计算。默认带 critic 变体用 `γ=0.99、λ=0.95`，与 DEX 100k 实际运行参数一致。纯 BPTT（`γ=1`、无末态价值项）仅作为开发集备选。正式计时前按开发集的物理跟踪质量、训练稳定性及耗时锁定一种，记录理由并在三个种子上复用。[官方变体参数](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L34)。策略优化先做总梯度范数裁剪 1.0，再逐元素裁剪至 ±0.1。策略 Adam 参数组 `β₂=0.95`，官方对匹配的中间线性层权重使用 Muon。记录实际参数分组。PPO 仍用 SONIC 自己的优化器和梯度裁剪配置。[return 默认 L81][m-return] · [重置分布 L147][m-sampler] · [终止分型 L98][m-end] · [BPTT 回报及裁剪 L103][m-survival] · [Adam 参数组 L75][m-adam] · [优化器分组 L19][m-optim] · [裁剪顺序 L49][m-clip]
5. **先连续，再量化。** 先跑新直通接口的 96 维连续 tanh（两槽，每槽 32 + 16 维），以 `MultiEncoderAE` 的确定性编码／共享解码及 learner 接口为参照，编码网络和辅助目标遵循第 2 节。物理跟踪成立后换 FSQ。连续／离散保持槽位、维度、网络宽度、解码器、参考、损失和展开长度一致。此处等容量指相同网络尺寸和潜变量维数。报告物理质量、每个标量维度的等级占用率、有效等级数及梯度。**计时的两条 FSQ 路线重新从零训练**，连续实验单列其成本。[MultiEncoderAE 连续路径 L190][m-cont] · [SONIC FSQ 形状 L34][s-fsq-shape] · [官方交替更新 L618][m-update]

## 5. 等闭环质量的加速比

**PPO 基线。** 将 SONIC 发布用的 `trl_ppo_aux / TRLAuxLossPPOTrainer` 及其 PPO 和辅助损失接到第 3 节的同一个 DEX IsaacLab 环境。以发布值 **4096 个并行环境、每环境 24 个控制步**为起点。保留 PPO 的随机策略采样、价值网络与更新规则，评测用动作均值。SuperMimic 使用第 4 节的动力学和 BPTT。两边部署形态相同，计入各自训练专用网络的开销。[发布训练器 L11][s-trainer-release] · [并行数 L27][s-env-count] · [每环境步数 L79][s-steps] · [训练器实现 L186][s-ppo] · [PPO 配置 L10][s-ppo-cfg]

**配对。** 按本轮约定使用 3 个配对种子。每对从同一组新初始化的 SONIC 编码器、FSQ 和两个解码器参数出发，两侧各自的训练专用模块也从零初始化。统一网络尺寸、辅助损失及权重、每种模态的采样概率、接触与奖励实现、有效窗口清单、初态规则、GMT 与延时分布、精度和硬件配额。两侧读取同一份带时间戳的配对窗口清单，使用同一 return 重置规则。其在线权重随各自实际回报演化，记录每窗访问次数。固定评测则逐窗复用相同初态、模态、扰动与延时序列。两侧用相同型号与数量的 GPU、CPU 配额和冷启动缓存条件。在分组训练集上开发，计时前冻结代码指纹、划分、评测清单、随机种子、预算及评测间隔。

### 物理验收与监测

以下数值继承第三版第 6 节的工程目标，均为**待测**。分开运行人侧和天工侧闭环，使用实际物理状态计算。两侧的共同目标取 retarget 的机器人相机、指尖和身体 FK。另报可见帧对人相机／原人手标签的端到端误差。计算 P95 时，每个有有效观测的片段总权重相等，段内有效观测均分该权重，附每段、每厂商的有效样本数和提前终止数。

| 用途 | 固定判据 |
| --- | --- |
| 计时达标 · 操作 | 两种编码器均须达到相机系可见拇／食指尖 P95 ≤20 mm、头部光轴 P95 ≤5°。在 PD 能完整回放的同一留出子集上，指尖 P95 还须 ≤ PD 的指尖 P95 + 5 mm，光轴 P95 须 ≤ PD 的光轴 P95 + 1°。先用同一 43 路伺服直接跟踪参考获得 PD 基准并锁定子集与分母。 |
| 计时达标 · 全身 | 两路标称回放的已执行时长／计划时长均 ≥95%，跌倒和提前终止均计入分母。14 个刚体的相对位置误差 P95 ≤同一已锁定的 43 路连续对照值 ×1.10 + 5 mm。计划时长按评测清单预先确定。 |
| 站位监测 | 逐段报告骨盆相对起始站位的 XY 漂移 P95，监测线 ≤50 mm。首次达标时间只取上面两行。并列相机完整朝向、光心、足滑、控制限幅和自身接触指标。 |
| 连续换 FSQ 的退化 | 同容量条件下报告指尖 P95 增量（工程目标 ≤3 mm）、光轴 P95 增量（≤1°）及量化等级占用。单列标称与随机化／长延时回放。 |
| 跨模态统一 | 在同一窗口、同一机器人状态上量逐槽逐维离散一致率、双向检索 Recall@1／@5，再用两路 token 分别驱动同一执行器，量指尖、光轴、时长覆盖的差。按双手可见、单手遮挡和恢复分层，并给打乱配对的检索基线。 |

**计时。** 从新进程启动到评测结果可确认为止，使用同一单调墙钟。两种训练器都计入加载、环境初始化、编译／预热、物理采集、辅助损失更新、同步与定期物理评测。SuperMimic 另计动力学拟合及想象展开，PPO 另计优势计算、策略及价值更新。共同的 PD 和连续标定成本单列，双方均不载入这些实验的策略或统计。用相同墙钟评测间隔和总预算，公布分项时长、GPU 小时、显存、物理转移数及模型展开步数。设备型号、实际环境并行数、评测间隔、预算和各项耗时**待测**。

计时清单固定为四个厂商各 6 个独立留出 episode，每个原点连续执行 125 个控制步。每次评测复用同一清单、权重、初始姿态、延时种子和 49 个仿真环境。一次重复在新进程中完成 24 段的两路回放，先计算片段等权 P95，再在完整重复之间计算均值和双侧 95% Student t 区间。误差用区间上界、时长覆盖用下界与原阈值比较，跨过阈值记为未确认。平均回报和漂移单列监测。A800 计时前在同一张独占卡上复核重复方差，冻结两种方法共同的次数与间隔。

对种子 `s`，`T(method,s)` 取**第一次连续两次通过全部计时门槛时，第二次评测结束**的时间。逐对计算 `S_s = T(PPO,s) / T(SuperMimic,s)`。三对均可计算时，报告三个比值及其中位数。预算内未确认的一侧标为“截至预算未达标”，报告末次质量和曲线，该对比值不作点估计。这样可区分训练节省的物理采样时间和世界模型、量化、辅助损失增加的计算时间。

## 6. 组件来源与实现路径

算法和工程的实现入口见下表。

| 组件 | 来源 | 路径 |
| --- | --- | --- |
| 两路编码、共享 FSQ、控制与运动学解码器、成对损失 | SONIC + 新写人侧字段和循环 | `GR00T-WholeBodyControl/gear_sonic/` 下的 [发布配置 L85][s-actor]、[all_mlp_v1.yaml L5][s-components]、[token_losses.py L528][s-recon-class]，逐项行号见第 2 节。天工实现位于 `tracking/models/sonic.py` 和 `tracking/models/token_losses.py`。 |
| 轨迹与连续窗口 | 新写 | 输入 runs/m2/human1m_100h/training.json、[retarget/v01.py L125][r-export]。按时间戳采样、局部坐标和可见掩码见 `tracking/reference.py`。 |
| 天工资产、伺服、GMT、延时 | DEX 包 + 新写颈手与队列 | `SuperMimic_pelvis_xy5cm_100k_training_20261110/` 下的 supermimic/env.py L37、robot.py L18、[config/dex_identified.json L37][d-id]、gmt_dr.py L21。天工扩展见 `tracking/env.py`。 |
| 14 点及相机、指尖、自碰的共享奖励 | DEX 包 + 新写 | DEX supermimic/mdp.py L110、[retarget/kinematics.py L79][r-fingers]。实现见 `tracking/tasks/kinematics.py` 和 `tracking/tasks/rewards.py`。 |
| 连续策略接口、世界模型、训练循环 | 官方 SuperMimic | `supermimic/src/supermimic/` 下的 [models.py L104（MultiEncoderAE）][m-ae]、[models.py L46（Dynamics）][m-dynamics]、[learners/wm_learner.py L101][m-wm-update]、[learners/policy_learner.py L99][m-policy-update]、[runners/supermimic_runner.py L600][m-loop]。 |
| 局部动力学与天工 BPTT 适配 | 官方 SuperMimic + DEX 包 + 新写 | [WorldModelEnv.step L84][m-step]、DEX supermimic/networks.py L89。43 轴表示、延时与 SONIC 可微观测接线见 `tracking/models/dynamics.py` 和 `tracking/learners/policy.py`。 |
| PPO 对照 | SONIC + 新写环境适配 | [config/trainer/trl_ppo_aux.yaml L1][s-ppo-hook]、[trl/trainer/ppo_trainer_aux_loss.py L186][s-ppo]。同一任务的观测、奖励和终止适配见 `tracking/learners/ppo.py`。 |
| 配对评测与墙钟记录 | 新写 | 实现见 `tracking/evaluate43.py` 和 `tracking/runners/repeatability.py`。保存每次物理评测的清单指纹、模态、种子、质量和重复间区间。正式达标时间需同时核验操作和全身门槛。 |

## 7. 后续工作与未决问题

**下一阶段。** 低层验收后冻结两个编码器、FSQ、运动学解码器和执行器，再设计 WAM 如何用当前原图、本体和语言预测未来 40–50 个源帧，以及如何把逐控制步、依赖机器人状态的 token 转成分组监督。保留原生 T2 作为可变长子任务关键帧、进度和结束边界的监督，未来原图与运动作为解码目标。第三版的组调度、双组前瞻、预览适配器与 29 路 CPU 预览结果均归入这一阶段，代码已移出主线并随实验产物归档。29 路 CPU 结果只验证旧网络前向兼容。100k checkpoint 可选用于排查 29 路身体工程映射，其权重、归一化统计和动作库均不参与本轮训练。

| 未决问题 | 何时、按什么证据确定 |
| --- | --- |
| 43 路伺服、手部耦合、腕部负载、相机外参和控制／观测延时是否与天工一致？ | **待测**。先做逐轴阶跃、时间戳及模型 FK 对照。实机回放在仿真留出清单锁定后单列，用相同限幅和参考对照实机与仿真的相机位姿、相机系指尖、足滑和中止原因，记录独立测量可见率。 |
| 有多少完整滑窗、遮挡窗和长展开起点可用于两侧？ | **待测**。按第 1 节重新索引训练／留出，分厂商报告窗口数、覆盖时长和截断原因。 |
| 自碰几何、探索噪声和新增奖励尺度如何取值？ | **待测**。用分离和接触姿态的网格间距校验胶囊体／球体代理误差，在训练集的开发子集确定数值，两侧在计时前锁定共享的任务配置。 |
| FSQ 梯度与世界模型在多步接触下是否可靠？ | **待测**。对照同容量 tanh 的真实物理跟踪、量化等级利用率、早步梯度及按有无接触分层的想象／物理误差。 |
| 同等质量究竟节省多少训练时间？ | **待测**。先测设备吞吐并锁定硬件、评测间隔与预算，再按三个配对种子发布第 5 节的墙钟比值、未达标项和分项成本。 |

[s-release]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L6
[s-time]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L48
[s-history]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L30
[s-g1]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L87
[s-human]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L90
[s-smpl]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L98
[s-kin-out]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L105
[s-reward]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L18
[s-trainer-release]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L11
[s-env-count]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L27
[s-steps]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L79
[s-actor]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_release.yaml#L85
[s-g1-mlp]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/encoders/g1_mf_mlp.yaml#L2
[s-tele-mlp]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/encoders/teleop_mlp.yaml#L2
[s-smpl-mlp]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/encoders/smpl_mlp.yaml#L2
[s-components]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/universal_token/all_mlp_v1.yaml#L5
[s-fsq-cfg]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/universal_token/all_mlp_v1.yaml#L30
[s-fsq-shape]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/universal_token/all_mlp_v1.yaml#L34
[s-dyn]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/decoders/g1_dyn_mlp.yaml#L2
[s-kin]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/decoders/g1_kin_mf_mlp.yaml#L2
[s-prop]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/manager_env/observations/policy/local_dir_hist.yaml#L4
[s-offset]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/envs/manager_env/mdp/commands.py#L360
[s-q]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/envs/manager_env/mdp/commands.py#L911
[s-rel]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/envs/manager_env/mdp/commands.py#L1964
[s-rel-current]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/envs/manager_env/mdp/observations.py#L959
[s-3pt]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/envs/manager_env/mdp/observations.py#L1348
[s-3rot]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/envs/manager_env/mdp/observations.py#L1430
[s-fsq-dim]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/modules/universal_token_modules.py#L231
[s-quant]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/modules/universal_token_modules.py#L691
[s-forward-quant]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/modules/universal_token_modules.py#L694
[s-cycle-path]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/modules/universal_token_modules.py#L1003
[s-coef]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/aux_losses/universal_token/g1_recon_and_all_latent.yaml#L11
[s-recon]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/losses/token_losses.py#L540
[s-mask-recon]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/losses/token_losses.py#L513
[s-recon-class]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/losses/token_losses.py#L528
[s-align]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/losses/token_losses.py#L692
[s-cycle]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/losses/token_losses.py#L786
[s-layout]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/losses/token_losses.py#L72
[s-ppo-hook]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/trainer/trl_ppo_aux.yaml#L1
[s-ppo]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/trainer/ppo_trainer_aux_loss.py#L186
[s-aux-sum]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/trl/trainer/ppo_trainer_aux_loss.py#L143
[s-ppo-cfg]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/algo/ppo_im_phc.yaml#L10
[m-loop]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L600
[m-update]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L618
[m-buffer]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L322
[m-collect]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L535
[m-return]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L81
[m-choose]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L79
[m-dynamics]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py#L46
[m-ae]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py#L104
[m-cont]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py#L190
[m-bc]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py#L205
[m-wm]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py#L25
[m-wm-pairs]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py#L152
[m-wm-update]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py#L101
[m-bptt]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L22
[m-survival]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L103
[m-adam]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L75
[m-freeze]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L83
[m-policy-update]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L99
[m-step]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py#L84
[m-env]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py#L89
[m-goal]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py#L163
[m-sampler]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/reset_sampling.py#L147
[m-end]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/reset_sampling.py#L98
[m-optim]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/learner_utils.py#L19
[m-clip]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/learner_utils.py#L49
[d-asset]: ../assets/robots/dex/provenance.json#L2
[d-id]: ../assets/robots/dex/dex_identified.json#L37
[d-no-delay]: ../assets/robots/dex/dex_identified.json#L329
[d-hash]: ../assets/robots/dex/dex_identified.json#L2
[r-export]: ../src/tiangong_rehearsal/retarget/v01.py#L126
[r-fingers]: ../src/tiangong_rehearsal/retarget/kinematics.py#L78
[r-coupling]: ../src/tiangong_rehearsal/retarget/kinematics.py#L82
[r-follow]: ../src/tiangong_rehearsal/retarget/kinematics.py#L100
[r-neck]: ../configs/robot_head.json#L3
[r-occlusion]: ../src/tiangong_rehearsal/retarget/continuous_arms.py#L276
[s-fsq-impl]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/quantizers/fsq.yaml#L1
