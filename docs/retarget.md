# 天工腰部、双臂和灵巧手重定向

用 Human‑1M 完整 episode 或自己的双手关键点，生成天工 3 和 Revo2 的离线训练轨迹。`python -m tiangong_rehearsal.retarget groot2` 生成手形先解、食指锚定的 `groot2.npz`。其中 `qpos` 是完整 MJCF 姿态，`action_qpos_rad` 默认是 28 维腰、臂、手动作，`head_qpos_rad` 是同一时钟上的两轴颈部动作。各数组附关节名。每段的根和腿固定，腰横滚默认锁定。`run` 命令可生成包含 `arm_hand.npz` 的多方法对照。

用这些轨迹训练天工的浮动基座跟踪器，见 [SONIC 与 SuperMimic 训练代码](tracking.md)。

## Human‑1M → 天工 v0.1 的 M0 基线

`groot2` 和 `head` 使用仓库的头部配置。颈偏航从活动头 URDF 读取（±60°），颈俯仰取配置中的 [−15°, +45°]，正值为低头。可用 `--robot-head PATH` 更换配置，`--neck-urdf PATH` 指定参考 URDF，`--head-pitch-range-deg -15 45` 覆盖配置中的俯仰范围。配置里的相对路径以仓库根目录为基准，限位写为 `null` 时沿用参考 URDF。报告逐轴记录实际范围与来源，轨迹记录俯仰符号。回放使用运行目录中带指纹的 MJCF。[头部配置](../configs/robot_head.json)

`--waist-range-deg 45 15` 是原命令的默认设置（偏航 ±45°、俯仰 ±15°）。三轴形式 `--waist-range-deg 45 25 -10 40` 表示偏航 ±45°、横滚 ±25°、俯仰 [−10°, +40°]，身体动作随之变为 29 维。腰的顺序是偏航、横滚、俯仰，读取时可用档案中的 `action_joint_names`。速度同序，由 `--waist-speed-deg-s` 指定。旧的双轴速度输入中，启用横滚时沿用俯仰速度。

102、96 两个完整 episode 的回归、从原始标签独立复算的相机系指尖误差和批量耗时估算见 M0 报告。`validation/` 中使用镜像俯仰限位 [−50°, +15°] 的历史产物在索引中按完整路径列出，查阅旧视频或训练清单时可同时核对对应模型。当前 `groot2` 报告中的训练门槛仍基于世界系指尖，v0.1 的相机系门槛属于 M1。

## v0.1 相机与指尖重定向

`v01` 读取完整 Human‑1M episode，用头部轨迹筛出能在固定站姿下重放的片段。每段用一个偏航和平移将人相机放到机器人工位，先求腰颈五轴，再把原始相机系的双手 21 点放到机器人实际达到的相机位姿下。臂手阶段锁住腰颈，训练图像直接引用原视频。区间均采用源帧号左闭右开。

```bash
PY=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -m tiangong_rehearsal.retarget v01 --shard "$SHARD" --episode 102 --out runs/v01_102
MUJOCO_GL=glfw "$PY" -m tiangong_rehearsal.retarget preview --run runs/v01_102 --out runs/v01_102/preview.mp4
"$PY" -m tiangong_rehearsal.retarget training-set --runs runs/v01_102 --out runs/v01_training.json
```

每个 episode 的 `segments.json` 记录完整 shard 路径、S0 结果、S1 候选、保留和剔除区间及各段指标。`--whole-episode` 只接受 S1 覆盖所有原始帧的 episode。重力按完整 episode 检查。三项运动均值在每个 S1 片段上检查，各段单独登记结果。相机链按手与胸壳间隙分配腰、颈俯仰；首次求解后用实际光心重拟合段平移，再求解一次。`--diagnostic-only` 可在独立目录查看运动门槛剔除的候选片段，诊断轨迹的 `robot_action_ok` 全为假，查看片段自身的几何表现用 `diagnostic_frame_ok`。

每个保留段的 NPZ 含 29 维身体动作、2 维颈部动作、双相机位姿、人体相机系关键点、机器人相机系 FK 指尖和逐帧原因位掩码。`metrics` 存放指标名称，数值字段为 `metric_<名称>`，支持 `allow_pickle=False`。段 P95 取屏蔽前全部有效拇、食指观测，单帧任一观测超过 20 mm 时屏蔽。训练读取器核对 SHA-256 并复算掩码；单段样本保留源时钟，机器人损失使用 `robot_action_ok`。采集者或场景相同的样本归入同一分组，`--holdout-fraction` 指定留出比例（默认 0.1）。`iter_training_episodes(..., split="train")` 和 `split="eval"` 分别读取对应分组。

第 3.3 版在 NPZ 逐帧保存双臂 TCP 雅可比最小奇异值 `metric_arm_jacobian_sigma_min`（旋转行乘 0.1 m），以及形状为 [帧, 左右, 7] 的限位余量 `metric_arm_limit_margin_deg` 和相邻帧速度比 `metric_arm_speed_ratio`。七轴依次是肩俯仰、肩横滚、肩偏航、肘俯仰、前臂偏航、腕俯仰、腕横滚。速度比分母取部署 URDF 的同名关节上限。超过额定速度报错，超过一半触发局部回退，回退失败时置 `joint_jump` 原因位。手部 21 点的胸壳支撑面距离、同侧肩腕距离和碰撞间隙也随轨迹保存。原碰撞体与补查腕、前臂外壳后的间隙各有一个字段，训练穿透门槛使用完整检查结果。

配对原始头部画面时，用 `head_video_frame_index` 定位该 MP4 按显示顺序计数的帧（从 0 开始）。`head_video_pts` 是容器的整数显示时间戳，乘以元数据 `video_time_base` 的分子再除以分母可得到秒。同一 MP4 可以包含多个 episode。计算机器人速度时使用采集时钟 `timestamp_ns`，采集间隙和视频帧间隔可能不同。将视频与动作一起训练时，索引保存在每个保留段的 NPZ 中。

## 按 GR00T 2 的顺序重定向

白皮书附录 B.1.1 描述了每次采集对 PICO 追踪器与解剖手腕做外参标定，借助 Manus 手套还原各指，再把人手放进重力对齐的机器人工位。每种任务可以设置工位偏移。附录 B.1.2 描述的是一套通用的几何求解顺序。人和机器人用食指尖作为 palm-box 原点，先在 22 自由度手上拟合拇指相对已解食指的向量和其余手指的骨段方向，再用七轴手臂几何 IK 将掌框原点送到人体食指目标。文中机器精度的腕部 FK 结果来自 1,024 组合成可达目标。[NVIDIA 白皮书，第 44 页](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=44)

天工版直接读取双手关键点和相机轨迹，同一组参数处理所有任务。自动工位配准对整段双手共用一个刚体变换，初始操作中心为 `(0.38, 0, 1.06)` 米。默认的头手联合模式还会在臂展约束下估计整段共用的平移。Human‑1M 的关键点和虚拟工位提供了 FK 评分参考，物体位姿以及工位在实物上的标定需要另行测量。

1. 每只 Revo2 用六个独立驱动拟合拇食指向量、开口距离和指骨方向。远端耦合、指尖位置、碰撞网格均取自天工模型。先检查同手指腹和指节的穿透，必要时在手部六维空间修正，允许指腹接触。遮挡帧的电机角在观测间插值，也重做碰撞检查。逐帧手部解保存在 `hand_stage_motor_rad[T,2,6]`。
2. 按固定手形从食指尖反算 TCP 目标。Revo2 的目标掌姿最多偏离名义掌姿 20°，用来补偿捏合方向的差异。指间距离越短，方向越容易受关键点噪声影响，求解器对掌部骨架朝向的权重相应越大。手臂先用 DEX_RETARGET 的天工 EVT2 SEW 几何解选初值，再求解手臂限位、时序、肘姿和避碰，并用腰颈与双臂共同细化轨迹。主锚点是食指，同时约束拇指的绝对位置。整段处理后逐点检查十二个手指驱动与第一阶段完全一致。[天工求解器](../src/tiangong_rehearsal/retarget/groot2.py)
3. 机器人头部使用 URDF 确认的 `camera_head_link` 光学坐标系。Human‑1M 的相机位置以米记录，旋转为 xyzw 四元数，光学前向为 +Z。相机、肘和双手共用一个配准。优化同时跟踪光心、完整朝向、左右拇指与食指的世界位置，以及它们在头相机里的视线方向。两轴颈部和两轴腰部按各自角度及角速度限位运动。腰偏航和俯仰默认分别允许 ±45° 和 ±15°。输入只有机器人世界坐标下的手点时，颈部保持默认，`camera_valid` 标明缺少相机监督。[Human‑1M 官方格式](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/blob/main/data/schema.json) · [头手联合几何](../src/tiangong_rehearsal/retarget/head_hands.py)
4. 从最终导出的关节角独立回放全部帧，分别统计左右手食指和拇指相对原始配准目标的误差。只有每指 P95 ≤5 mm、最大 ≤20 mm，且全段躯干、臂与其他机器人连杆、同手内部穿透各自 ≤5 mm 的 episode 才进入训练清单。训练读取器同时返回手部观测掩码和颈部相机掩码。被淘汰的完整轨迹和逐项理由保存在验证目录。

```bash
PY=.venv/bin/python
# SHARD 指向含 meta/info.json 的完整 Human-1M 分片
"$PY" -m tiangong_rehearsal.retarget groot2 --shard "$SHARD" --episode 96 --out runs/groot2_96
"$PY" -m tiangong_rehearsal.retarget score --model runs/groot2_96/robot_head.xml --targets runs/groot2_96/targets.npz \
    --trajectory runs/groot2_96/groot2.npz --camera
"$PY" -m tiangong_rehearsal.retarget training-set --runs runs/groot2_96 --out runs/training.json
```

相同工位的人手关键点可以用 `--points validation/workcell/human1m_96/targets.npz` 直接复测。手臂几何后端默认查找本机的 `~/Desktop/DEX_RETARGET/whole_body_ik`，其他安装位置用 `--dex-root` 指定。缺少该仓库时从数值 IK 初始化，报告中的 `arm_backend` 记录实际选用的后端。

### 头和双手一起跟踪

人的采集工位与天工底座没有实测变换。默认在整段用一个固定偏航和平移配准，平移同时考虑光心、指尖视线和机器人的臂展。若指尖或碰撞门槛未通过，会尝试减小整段平移。超出整条肩臂链长度上界的候选会跳过。每次尝试记入 `placement_trials`。校准过的工位可传 `--fixed-workcell` 和已配准的 `--points` 锁定其变换。显式给定 `--workcell-center` 或 `--workspace-offset` 也会锁定放置。所有模式都用一次配准保留人手与头相机逐帧的相对几何。相机外参默认为单位阵，可用 `--head-extrinsic` 传入实测的“源相机到机器人光学参考帧”变换。

求解器按源时钟抑制关节角速度及加速度，优先连续的臂姿并在手臂雅可比接近降秩时增加避奇异项。平滑提议重新投影到观测指尖并检查碰撞、限位和速度。被遮挡的手保留原时钟与掩码。报告中的 `temporal` 给出臂与手的速度、加速度、jerk、近奇异观测数和最坏帧。近奇异使用归一化任务雅可比最小奇异值 0.02 作为诊断阈值。

每段 `groot2.npz` 同步保存 `head_qpos_rad[T,2]`、`action_qpos_rad`（默认 28 维）、`source_camera_world`、`head_target_world` 和 `robot_camera_world`。相机矩阵均为 `T_world_from_optical`。位置和旋转的观测掩码分别为 `camera_position_valid`、`camera_valid`。相机视线误差是同一指尖在人的光学坐标系和机器人光学坐标系中两条单位方向的夹角。它允许直接比较手在两幅视野里的方向，无需假定两支镜头使用相同焦距或畸变。

```bash
RUN=validation/head_hands/human1m_102
"$PY" -m tiangong_rehearsal.retarget preview --run "$RUN" --baseline-run validation/gr00t2/human1m_102 \
    --viewpoint --out runs/head_hands_102/viewpoint.mp4
"$PY" -m tiangong_rehearsal.retarget preview --run "$RUN" --camera-render --out runs/head_hands_102/head_camera_replay.mp4
"$PY" -m tiangong_rehearsal.retarget training-set --runs validation/head_hands/human1m_* \
    --camera-center-p95-mm 100 --camera-axis-p95-deg 15 --view-p95-deg 10 \
    --out runs/training/head_hands_view.json
```

### 头手独立 FK 回放结果

同一机器人的旧版与新版均由 `score --camera` 从关节角和源相机记录重新计算。三项视角指标针对同一时钟。指尖 P95 取左、右拇指和食指四组的最差值。原始手在源相机坐标系下的 21 点也逐帧复核了一遍。

| 完整示范 | 光心平均距离，旧 → 新（cm） | 指尖视线平均夹角，旧 → 新 | 新版光轴平均夹角 | 新版指尖 P95 | 通过的筛选 |
| --- | ---: | ---: | ---: | ---: | --- |
| 打包 96，450 帧 | 20.0 → 14.8 | 17.4° → 13.1° | 15.4° | 3.98 mm | 手部与碰撞 |
| 折纸盒 102，515 帧 | 18.3 → 7.3 | 5.8° → 2.0° | 11.0° | 4.52 mm | 手部、碰撞、视角 |
| 开伞 2be0/5，810 帧 | 20.4 → 5.3 | 24.6° → 3.9° | 9.5° | 4.28 mm | 手部、碰撞、视角 |

此处为视觉训练示例选用的 P95 上限是光心 100 mm、光轴 15°、指尖视线 10°。折纸盒三项分别为 79.4 mm、14.3°、4.3°，开伞为 94.1 mm、12.7°、6.7°。打包的光心和视线 P95 分别达到 501.6 mm 和 24.4°。这一段源相机两个最远光心之间相距 78.6 cm，本次固定下半身解的光心跨度为 31.1 cm。额外验证 97 的 5,381 帧整段保留，指尖超出 20 mm 上限。仅筛手部与碰撞时可用 1,775 帧，加入视角门槛后可用 1,325 帧。折纸盒固定旧工位的对照光心平均误差为 18.3 cm，说明上述光心改善有一部分来自整段重新配准。四段均沿用单位相机外参。

旧版到新版，每帧取 14 个臂关节的最大绝对加速度再求整段 P95，打包为 148.1 → 139.9、折纸盒为 225.1 → 146.4、开伞为 275.8 → 142.8 rad/s²。三段可收录轨迹均没有低于 0.02 阈值的有效手臂观测。打包第 425 帧仍有约 670 rad/s² 的峰值。视角视频的角度图以空心标出人体目标，实心标出机器人实际指尖。另一个三栏回放把同一机器人从人的记录位姿与机器人实际头相机位姿各渲染一次，共用竖直视场 100° 的虚拟镜头。实机镜头内参、畸变以及光心到 `camera_head_link` 的安装偏差需要实测。

### 仅跟随光轴的上一版结果

从原始 shard 用同一条 `groot2` 流程生成 4 段、共 7,156 帧。用 `score --camera` 从保存的关节角独立回放，按左右手分别计算有效观测的 P95，表中取较大一侧。最大值覆盖两手的食指和拇指。训练清单收录全部通过的 1,775 帧。

| 示范 | 帧数 | 食指 P95（mm） | 拇指 P95（mm） | 指尖最大误差（mm） | 整段筛选 |
| --- | ---: | ---: | ---: | ---: | --- |
| 胶带打包 96 | 450 | 2.72 | 3.12 | 18.44 | 收录 |
| 折纸盒 102 | 515 | 4.23 | 4.13 | 14.72 | 收录 |
| 解带开伞 2be0/5 | 810 | 4.13 | 4.48 | 9.22 | 收录 |
| 额外验证 97 | 5,381 | 5.41 | 5.57 | 566.90 | 排除 |

同一工位、同一时钟回放上一版头腰联合轨迹时，打包和开伞的同手最大穿透为 12.28 和 11.48 mm，新版分别为 0.39 和 0.40 mm。打包左腕的姿势可在同步回放中查看，3.33 秒时左肘低于肩约 230 mm。折纸盒保留第一阶段手形后，腕点 P95 从 14.00 升到 28.19 mm。三段经验结果反映了固定 Revo2 手形对腕、掌和指尖造成的取舍。指标针对虚拟工位中的运动学，物体接触力和真实抓取成功率还需执行评测。

第 97 段第 153 帧的右食指目标处于机器人坐标 `(1.152, −0.329, 1.483)` m。将肩至食指各段长度之和作为臂展上界，在允许的腰姿中每 1° 取样，并为肩位在网格内的变化再扣除 5.55 mm，仍能证明这一帧至少差 268.43 mm。整段实测最大值 566.90 mm 出现在第 182 帧。该段保留了原坐标、观测掩码和完整时钟，训练读取器会跳过整个 episode。

## run 命令的联合 IK 与对照

1. 读取左右手各 21 个关键点、有效掩码和时间戳。默认 `--registration workcell` 使用原始相机的旋转和平移，按 `p_world = R_cam @ p_cam + t_cam` 重建双手。在双手同时可见的帧估计典型朝向和拇指、食指中点的位置，以一个固定的偏航和平移把整段放进机器人工作区。没有双手同时可见时使用有手可见的帧。默认操作中心为机器人世界坐标 `[0.38, 0, 1.06]` m，可用 `--workcell-center X Y Z` 指定。该中心是虚拟工位假设，变换矩阵保存在报告的 `input.robot_world_from_recording`。旧头部配准可用 `--registration gravity` 复现。[NVIDIA 数据字段](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/blob/main/data/schema.json)
2. 在人手和机器人手上分别用腕部和四个掌指关节建立掌部坐标轴。求解 Revo2 每手六个独立关节，拟合拇指相对食指的三维向量和五指骨段方向。远端关节按实际 MJCF 的 equality 耦合，骨段长度、安装旋转、指尖 site 和限位均从模型读取。
3. 两种锚点共用同一组手指角。腕部组让机器人手掌基座对齐人体腕点，食指组用求出手形后的真实指尖到 TCP 的偏移反求手臂目标。两组使用相同的掌部朝向、输入帧、关节范围和连续性设置。这一设计取自 GR00T 2 白皮书附录 B.1.2 的手部先解、手臂后解与食指锚定。Revo2 手部用有界数值 IK，掌部坐标轴是本项目的实现约定。[GR00T 2 白皮书](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf)
4. 手臂可以使用数值阻尼最小二乘，也能直接调用 `DEX_RETARGET/whole_body_ik` 原始的 `EVT2SEWArm` 几何求解器。后者读取同一套天工关节和 TCP，在胸部系求解，返回原始的精确、放宽肘角或投影状态。Human‑1M 缺少人体肘部测量时，肘部摆角参考来自机器人同锚点数值 IK 的姿态。有配对的外部轨迹或肘部观测时可以显式传入。所有误差均对投影前的人体目标计算。
5. `fingertips` 在上述解上联合优化每侧 7 个臂关节、2 个拇指驱动和 1 个食指驱动。目标包含食指的绝对位置、拇指尖相对食指尖的三维向量、掌朝向、腕位置和相对初始手形的偏差。有界最小二乘的解析雅可比包含远端关节的耦合。算法沿时间正向、反向各解一次，再在符合手臂速度约束的候选间选取整段轨迹。此方法使用后续观测，适用于离线生成训练数据。[双指求解器](../src/tiangong_rehearsal/retarget/fingertips.py)
6. `fingertips_waist` 从固定腰轨迹出发，每 0.2 秒选取指尖误差最大的观测。超过 3 mm 时，双手共同求解同一对腰部偏航、俯仰角。优先处理大误差，邻近腰部姿态必须能在给定时间内互相到达。整段腰部轨迹尽量靠近默认姿态，随后在这个腰姿上重新求解双臂并回放全部帧。人体世界坐标目标和左右手掩码贯穿整个对照。[腰部求解器](../src/tiangong_rehearsal/retarget/waist.py)
7. `arm_hand` 使用同一腰部计划，联合拟合拇指和食指的位置、腕部位置、掌朝向与手肘，并用模型碰撞几何约束手臂到躯干的距离。有肘部观测时优先使用观测，其次使用配对的上身轨迹。两者都缺失时，以机器人默认上臂方向选择肘部绕肩腕连线的摆向。合成两臂并插值之后，对全部帧检查手臂与机身、另一条手臂和对侧手的穿透，发生冲突时优先移动缺测侧。速度和关节限位继续生效。[臂手求解](../src/tiangong_rehearsal/retarget/posture.py) · [双臂碰撞修正](../src/tiangong_rehearsal/retarget/self_collision.py)

**站姿**采用本机 DEX_MOSAIC 的 EVT 初始站姿。根位置为 `[0, 0, 0.95]` m，双侧髋俯仰、膝、踝俯仰为 `[-0.25, 0.50, -0.25]` rad，腰角从零开始。默认允许偏航 ±45°、俯仰 ±15°，速度上限分别为 30°/s 和 15°/s，并与模型关节限位取交集。`--waist-range-deg 45 15` 和 `--waist-speed-deg-s 30 15` 可独立调整，范围设为零即锁定该轴。可用 `--stance my_stance.json` 指定默认姿态，或用 `--stance mjcf` 选择模型的 `qpos0`。本机模型是天工 3 + Revo2 Silver 的 58 维 MJCF，使用公开 Revo2 几何作为 Pro 手的仿真替代。相机外参默认单位变换，可用 `--head-extrinsic` 传入已标定的 4×4 JSON 矩阵。[站姿配置](../configs/standing.json)

## 运行一个完整 episode

在本目录运行。示例使用本机已有的 Python 环境。换机器时按 `requirements.txt` 安装依赖，并用 `--model` 或 `TIANGONG_MJCF` 指向完整模型包里的 XML。原始 SEW 后端还用到 C++17、Eigen3 和 pybind11 头文件，扩展缓存在 `XDG_CACHE_HOME` 下。

```bash
PY=.venv/bin/python
DEX="$HOME/Desktop/DEX_RETARGET/whole_body_ik"
DATA=/media/eai/1d75a127-6f52-4fb4-be90-2dd13411d978/human-1m-100k-head-500h/ready
SHARD="$DATA/release-staging/oss_100k_v1/vendors/vendor_ee4c2f1e8a8c7b31e5903881ac5a000d/batch_ecf57dea7a5db758745e00aa7eca297d/v0/shard_00"
OPENBLAS_NUM_THREADS=1 "$PY" -m tiangong_rehearsal.retarget run --shard "$SHARD" --episode 96 \
    --dex-root "$DEX" --out runs/episode_96
```

`report.json` 的 `primary_method` 指定训练清单所用的轨迹。`run` 使用 `arm_hand`，`groot2` 使用同名的两阶段轨迹。`fingertips.npz` 和 `fingertips_waist.npz` 分别保留固定腰和活动腰的双指对照。`wrist.npz` 和 `index.npz` 为数值 IK 对照，`dex_wrist.npz` 和 `dex_index.npz` 为原始 SEW 后端对照。新轨迹含原始时钟、左右手有效掩码、逐帧指尖与腕掌误差、每侧相对肩部的肘高、左右臂对躯干的穿透，以及手臂与机器人各部位之间的最大穿透 `fk_arm_self_penetration_mm[T]`。同手内部的穿透另存于 `fk_hand_internal_penetration_mm[T]`，`groot2` 单独对该项执行整段筛选。两项指标均使用机器人自身的碰撞几何。

四个单向对照在单手缺测时保持其上一姿态。`fingertips` 在缺测区间按实际时间插值，开头缺测从初始姿态过渡到首个观测，末尾缺测保持末次姿态。缺测手始终保留原有掩码，恢复观测的帧参与打分。手臂的逐关节速度上限默认为 12 rad/s，可用 `--arm-slew-rad-s` 调整。实机手指的速度和力矩能力需另行验证。

## 筛选训练 episode

对每只出现过的手分别计算食指、拇指的误差。任一项 P95 大于 5 mm、最大值大于 20 mm，或任一帧手臂与机器人其他部位的穿透超过 5 mm，都会排除整个 episode。碰撞检查包括缺测和插值帧。缺少有效手部观测或完整碰撞测量的轨迹也会排除。三个阈值可用 `--train-p95-mm`、`--train-max-mm` 和 `--train-self-max-mm` 调整。

```bash
"$PY" -m tiangong_rehearsal.retarget training-set \
    --runs validation/workcell/human1m_96 validation/workcell/human1m_102 validation/workcell/human1m_2be0_5 \
    --out runs/training/workcell.json
```

清单的 `episodes` 仅含通过筛选的完整轨迹，`rejected` 记录落选原因和实测值。生成清单时逐项核对目标、原始帧号、时钟和掩码，从归档的逐帧 FK 误差重新计算门槛。已有清单上的文件发生变化时，训练读取器会要求重新筛选。同一 episode 的不同工作空间配准分别建清单。

此前的联合 IK 已处理打包、折纸盒和开伞 3 个完整 episode，共 1,775 帧，均通过当时的指尖和臂部碰撞筛选。联合 IK 训练清单 旧版头部配准和在其基础上平移的两组轨迹各有 0 段通过完整自碰撞检查。旧平移版的折纸盒、开伞在两手之间仍有超过 5 mm 的穿透。

```python
from retarget.training import iter_training_episodes

for episode in iter_training_episodes("runs/training/workcell.json"):
    actions = episode["action_qpos_rad"]  # [完整帧数, 28]
    hand_observed = episode["valid"]      # [完整帧数, 左右手]
```

## 验证自己的轨迹

- 已有与人体目标同步的天工 `qpos` 时，用 `score` 从磁盘独立回放。外部 NPZ 至少含 `qpos[T,nq]` 和同一录制时钟的时间戳，支持 `timestamp_ns[T]` 或原 DEX 档案的 `source_relative_time_s[T]`。关节顺序须对应传入的 MJCF。提供 `source_id`、`frame_index`、`joint_names` 时会逐项核对。没有源 ID 的旧格式需要自行确认录制对应关系。项目生成的轨迹还绑定模型与目标指纹。
- 自己的手部观测可用 `run --points capture.npz`。必需字段是 `points[T,2,21,3]`（机器人世界坐标、米、左手在前）、`valid[T,2]`、严格递增的 `timestamp_ns[T]` 和 `frame_index[T]`、标量 `source_id`。21 点依次为腕、拇、食、中、无名、小指，各指四点。可选 `elbows[T,2,3]` 与关键点共用坐标系。
- 若同一次录制还提供 `whole_body_ik` 的 `trajectory_cc.npz`，在 `run` 中加 `--prior trajectory_cc.npz --prior-model /path/to/source.xml`。按名称导入双臂，保留本项目的固定站姿，并额外输出 `prior_arms.npz`，用于比较原来的双臂姿态配上相同手形后的误差。时间戳必须与这次手部观测匹配。

```bash
"$PY" -m tiangong_rehearsal.retarget score --targets runs/episode_96/targets.npz \
    --trajectory runs/episode_96/dex_index.npz --out runs/episode_96/replay.json
```

要验证原仓库已经生成的五点结果，`dex-audit` 会读取原始 `TargetBuilder`、标定配置和机器人模型，独立重算头、双腕、双脚的物理坐标。已有同步示范抓取窗的运行方式如下。

```bash
DEMO="$HOME/Desktop/DEX_RETARGET/paper_drafts/paper_assets_20261115/01_synchronized_demo"
"$PY" -m tiangong_rehearsal.retarget dex-audit --root "$DEX" --window "$DEMO/frames/grasp/wb_ik_window.npz" \
    --config "$DEMO/actual_solver_config.json" --out runs/dex_grasp.json
```

## 已跑过的验证

### 天工头部偏航与俯仰（历史镜像限位）

本项目使用的 Revo2 Silver URDF 将 `head_yaw_joint` 和 `head_pitch_joint` 固定。本机部署仓库的天工 3 URDF 将它们定义为转动关节，偏航范围为 ±60°，俯仰字段为 −50° 到 +15°。本节历史结果使用该俯仰字段。以头部相机光轴做 FK 校验，正俯仰对应低头。M0 已通过项目配置把该轴修正为 −15° 到 +45°。DEX EVT2 的俯仰轴符号相反。

`head` 在输出目录生成带这两根转轴的 MJCF，按关节名搬运已有身体轨迹，按同一 episode 的帧号和时钟读取头戴相机四元数。在每帧实际腰姿下拟合相机光轴。绝对朝向方案直接跟随配准后的光轴。相对俯仰方案给整段俯仰加同一个偏置，优先将其第 5 至第 95 百分位放进机械限位，以保留抬头、低头的节奏。这个偏置是离线动作映射参数。两组都使用标准差 100 ms 的时间平滑，偏航和俯仰速度分别限制为 90°/s 和 60°/s，并受 URDF 速度限制。

第 96 段共 450 帧。固定头、跟随绝对朝向和相对俯仰的平均光轴误差分别为 51.1°、27.7° 和 35.5°。绝对方案全程低头 15°。相对方案给原俯仰减去 34.6°，实际从抬头 8.4° 到低头 14.9°。两种运动的双手十个指尖与固定头基线的最大位置差均为 0 mm。输出 `head_motion.npz` 保存两轴角度、相机观测掩码、相机 FK 变换和两版完整姿态，其中 `qpos` 为相对俯仰、`absolute_qpos` 为跟随绝对朝向。现有训练清单仍使用 28 维身体动作。

```bash
"$PY" -m tiangong_rehearsal.retarget head --run validation/workcell/human1m_96 --out runs/historical_head_96 --head-pitch-range-deg -50 15
```

在文末的离屏渲染环境中加 `--video` 可生成同步回放。橙色箭头为人的头戴相机朝向，青色箭头为天工相机朝向。

### 腰颈协同跟踪头戴相机

`head --coordinate-waist` 让腰在原运行允许的范围和速度内分担低头与转向。原来为伸手用到的腰部偏航作为时间锚点保留。求解器在新的躯干姿态下重新拟合双手，降低估算肘部姿态的权重，有真实肘部观测时继续按观测拟合。手在画外时，使用原机器人轨迹的腕位姿作为先验，并按实际时钟接回观测。每个候选都与原始配准使用相同的相机记录和人手目标。若指尖或碰撞筛选失败，求解器逐步减少腰部辅助，最后可回退到原身体轨迹。

下面是三个完整 episode 的相机光轴夹角。每格为平均值 / P95，单位为度。三段的两种协同轨迹都通过了各自原有的指尖和自碰撞筛选。

| 示范 | 帧数 | 原腰轨迹 + 活动头 | 腰颈协同，精度优先 | 腰颈协同，保留点头 |
| --- | ---: | ---: | ---: | ---: |
| 打包 | 450 | 27.72 / 34.72 | 13.78 / 23.95 | 18.93 / 24.30 |
| 折纸盒 | 515 | 25.88 / 29.27 | 10.95 / 14.27 | 12.62 / 14.29 |
| 开伞 | 810 | 24.25 / 27.70 | 9.33 / 12.82 | 11.09 / 12.87 |

打包段的头戴相机平均向下 42.02°。原腰部轨迹下，忽略速度约束逐帧搜索可得平均误差 27.54°，搜索容差为 0.02°。允许腰前倾 15° 后，当前模型的相机最多向下约 30°。单看向下角度已给出 12.20° 的整段平均误差下界。精度优先时颈俯仰 450 帧都在低头 15° 的限位。保留点头的版本等权混合可执行的绝对和相对俯仰，颈俯仰在低头 4.55° 到 15.00° 之间变化。

第 96 段有左手 307 帧、右手 338 帧可评分。左右腕位置 P95 分别从 27.97、18.35 mm 降到 23.28、16.72 mm，左腕最大误差从 53.21 变为 56.52 mm。分手、分指统计的拇指和食指 P95 最高为 2.48 mm，单帧最大为 18.66 mm。全部 450 帧的手臂对躯干最大穿透为 0 mm，手臂与机器人其余部位的最大穿透为 0.77 mm。遮挡区间的手位姿仍是估计值。

```bash
RUN=validation/workcell/human1m_96
"$PY" -m tiangong_rehearsal.retarget head --run "$RUN" --out runs/historical_head_waist_96 --coordinate-waist --head-pitch-range-deg -50 15
"$PY" -m tiangong_rehearsal.retarget score --model runs/historical_head_waist_96/robot_head.xml --targets "$RUN/targets.npz" \
    --trajectory runs/historical_head_waist_96/head_motion.npz --camera
```

此模式的 `head_motion.npz` 中，`qpos` 是精度优先的全身轨迹，`balanced_qpos` 是保留点头的全身轨迹，`absolute_qpos` 是原腰轨迹上的活动头基线。`action_qpos_rad` 存储从新 `qpos` 提取的 28 维腰、臂、手动作，`coordinated_head_rad` 另存颈部偏航和俯仰。角度按弧度保存，时间、双手和相机的有效掩码随档案提供。每个目录单独保存仿真模型和评估结果。

### 打包第 96 段的左手修正

对同一段 450 帧、同一条头部视频和相同掩码进行了回放。3.33 秒时，旧轨迹的左肘高于肩 23.1 cm，新轨迹低于肩 23.5 cm。旧轨迹左掌根在 4.43 秒穿入躯干碰撞几何 145.4 mm，尽管当帧食指误差仅 0.046 mm。新版整段双臂对躯干穿透为 0 mm，手臂自碰撞最大 0.91 mm。左腕位置误差 P95 从 71.9 降至 28.0 mm，掌朝向误差 P95 从 38.4° 降至 19.7°。这些误差各自以对应配准的人手目标计算。源分片提供双手和相机位姿，肘部姿态来自求解器的估计。实物抓取成功率需要带物体的执行评测。

### 旧配准的活动腰与固定腰对照

打包第 448 帧的双手同时有效。固定腰时右食指误差为 106.82 mm，允许转腰和俯仰后为 **0.108 mm**。该帧偏航 +40.69°、俯仰 +14.10°，左食指误差 0.091 mm，左、右拇指误差分别为 0.573 mm、1.019 mm。打包整段的食指最大误差为 0.335 mm。折纸盒原配准整段保持默认腰角，开伞原配准最大偏航和俯仰绝对值分别为 14.41°、11.85°。

### 固定腰的双指精度与躯干穿透

下表对所有有效单手观测统计，从导出的关节角独立做 MuJoCo 正运动学。三个 episode 都是完整轨迹，根、腰、腿固定。保持原头部配准、目标坐标、掩码和时钟，用同一输入比较旧 SEW 食指跟踪和双指联合求解。开伞来自另一批次，按 episode 序号和长度预选。位置误差单位为 mm。GR00T 2 白皮书附录 B.1.2 的机器精度实验使用 1,024 组合成可达腕部目标，本表使用真实采集的人体关键点作为目标。[GR00T 2 白皮书](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf)

| 完整示范 | 有效单手观测 | 旧 SEW 食指均值 | 双指求解的食指均值 / P95 / 最大 | 拇指均值 / P95 | 两个指尖同时 ≤1 mm | 手臂或手穿透躯干 >1 mm 的视频帧 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 胶带打包与搬筐 | 645 | 24.01 | 0.854 / 0.492 / 106.82 | 2.051 / 3.232 | 524 / 645 | 374 / 450 |
| 折纸盒 | 1,018 | 17.00 | 0.027 / 0.061 / 0.206 | 0.320 / 1.249 | 944 / 1,018 | 506 / 515 |
| 解带开伞 | 1,585 | 27.32 | 0.050 / 0.135 / 0.248 | 0.788 / 2.657 | 1,274 / 1,585 | 283 / 810 |

原头部配准把打包片段 106 个食指目标、折纸盒片段 36 个目标放在固定躯干碰撞网格的凸包内超过 1 mm。打包第 139 帧左手目标深达 68.9 mm。要求指尖留在躯干外时，该点的绝对位置误差至少为 68.9 mm。左手首次出现的第 37 帧，食指误差从 523.98 mm 降至 0.093 mm。第 448 帧右手横跨身体，双指求解的食指误差仍为 106.82 mm。

第二个实验把整段任务相对机器人**统一前移 0.22 m、下移 0.12 m**。三个 episode 都用同一平移，保留所有帧、人体手形、两手间距和机器人站姿。这是另设的虚拟工作空间。下表中的误差以平移后的目标为参照，相机与实物桌面仍需实测标定。

| 完整示范 | 食指均值 / P95 / 最大 (mm) | 拇指均值 / P95 (mm) | 掌朝向 P95 | 两个指尖同时 ≤1 mm | 手臂或手穿透躯干 >1 mm 的视频帧 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 胶带打包与搬筐 | 2.627 / 8.451 / 116.35 | 6.596 / 49.22 | 46.73° | 461 / 645 | 71 / 450 |
| 折纸盒 | 0.010 / 0.015 / 0.115 | 0.188 / 0.822 | 6.32° | 978 / 1,018 | 0 / 515 |
| 解带开伞 | 0.061 / 0.061 / 3.923 | 0.946 / 3.514 | 13.18° | 1,319 / 1,585 | 0 / 810 |

穿透深度读取 MuJoCo 中双臂和手部碰撞几何与 `waist_pitch_link` 碰撞几何的接触距离，统计全部视频帧。它是回放诊断。物体接触、抓取成功率、传动间隙与真机绝对精度需要单独测量。[碰撞诊断实现](../src/tiangong_rehearsal/retarget/clearance.py)

```bash
# 用已保存的原目标复现实验，三个数是机器人世界坐标中的平移，单位 m。
OPENBLAS_NUM_THREADS=1 "$PY" -m tiangong_rehearsal.retarget run --points validation/human1m_102/targets.npz \
    --dex-root "$DEX" --workspace-offset 0.22 0 -0.12 --out runs/fold_placed
"$PY" -m tiangong_rehearsal.retarget score --targets runs/fold_placed/targets.npz \
    --trajectory runs/fold_placed/fingertips.npz --out runs/fold_placed/replay.json
```

### 腕部和食指锚点对照

两个完整 Human‑1M episode 都来自同一分片，包含 965 个视频帧和 1,663 个有效单手观测。下表是从导出的角度重算的食指位置误差，单位为 mm。全身轨迹里被冻结的坐标最大变化均为零。

| 示范 | 有效单手观测 | 数值 IK 跟腕 → 跟食指，均值 | 原 SEW 跟腕 → 跟食指，均值 | 原 SEW 跟腕 → 跟食指，P95 |
| --- | ---: | ---: | ---: | ---: |
| 胶带打包与搬筐，450 帧 | 645 / 900 | 24.59 → 10.88 | 34.20 → 24.01 | 99.16 → 99.94 |
| 桌面折纸盒，515 帧 | 1,018 / 1,030 | 15.95 → 3.73 | 28.10 → 17.00 | 60.51 → 53.82 |

打包片段中左手第 37 帧恢复有效，固定站姿和连续性设置下，原 SEW 食指组最大误差为 **524 mm**。捏合向量的均值也没有随食指均值同步改善。这两段适合检查坐标、遮挡恢复和臂手求解器的取舍；抓稳物体和真机误差仍需另行测量。

原仓库的接近、抓取、释放各 61 帧也已独立回放。抓取窗按原配置的世界坐标计算，左、右腕平均误差分别为 **5.90 mm、21.48 mm**。该档案提供腕部和指节观测，缺少经标定的真实指尖，指尖比较使用上面的 Human‑1M 数据。审计文件同时提供世界系、仅去头部平移、以及各自物理头部局部系三种指标；既有求解器的头部俯仰偏置会影响最后一种指标。

视频使用原始头部流的 episode 起始时间，重放两条 MuJoCo 轨迹。橙色十字为人体食指目标，青色球为机器人 FK。以下命令使用这台机器已有的离屏渲染环境和 FFmpeg。

```bash
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  "$DEMO/.venv/bin/python" -m tiangong_rehearsal.retarget preview --run runs/episode_96 --out runs/episode_96/comparison.mp4
"$PY" -m pytest -q tests
```

使用 `--backend posture` 查看臂手修正、逐手腕部误差和躯干穿透。`--baseline-run` 可指定同一 episode 的旧运行目录作同步对照，两列各自使用对应配准的人手目标。使用 `--backend fingertips` 可比较同一配准下的食指锚点与双指联合求解。
