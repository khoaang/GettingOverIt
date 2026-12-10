# GettingOverIt — Mac native experiment runner

这个版本在 macOS 上直接用 Python 控制 USB serial 和 USB camera，不需要 ROS 2。第一阶段实现：单步/批量 rail locomotion、eye-in-hand 位移测量、自动保存实验记录。相机安装按当前机器人设置：随 `wrist_roll` 一起转动，不随夹爪开合移动。

## 现在可以运行的离线演示

在本目录运行。环境安装只需做一次；`uv.lock` 固定依赖版本，Python 使用 3.13。

```bash
uv sync --group dev --frozen
.venv/bin/goi-mac --config config.example.json plan --mm 10
.venv/bin/goi-mac --config config.example.json demo
.venv/bin/python -m pytest -q
```

`plan` 计算示例轨迹；`demo` 跑完整的实验与日志流程，使用明确标为 `simulation` 的模拟反馈。两者都不打开 serial 或 camera。Demo 的 80% 位移增益是人为设定，用于检查“请求值”和“测量值”分开记录，不是机器人实验结果。

原仓库必须保留本目录的相对位置：程序复用 `../src/arm_driver/arm_driver/kinematics.py` 和 `protocol.py`。安装采用 editable 模式，不要单独搬走 `.venv` 或将这个包当作独立 wheel 部署。

## 测量与动作流程

```text
读取实际 joints + 拍固定 tag → FK / hand–eye → 机器人底座位置 s_before
闭合夹爪 → 接近 → 压桌 → 推进 → 抬起 → 回到 observation pose
读取实际 joints + 拍固定 tag → FK / hand–eye → 机器人底座位置 s_after
CSV: command_mm, displacement_mm = (s_after − s_before) × 1000
```

采用 `T_A_B` 将 B 坐标转到 A。B 是底座，E 是随 wrist roll 转动的末端刚体，C 是相机，W 是固定 tag：

```text
T_W_B = inverse(T_B_E(q_measured) · T_E_C · T_C_W)
s = rail_direction_W · (position_W_B − rail_origin_W)
```

`T_B_E` 包括 yaw、shoulder、elbow、wrist pitch、wrist roll；`T_E_C` 通过 hand–eye calibration 求出。E 的虚拟原点位于 wrist-pitch pivot，+x 沿末端 link；模型假设 wrist-roll 轴沿该方向，固定 camera offset 吸收到 `T_E_C`。夹爪关节不参与相机 FK。

不同 arm pose 的测量可通过 FK 补偿。本版每次 stroke 后仍回到用户教过的 observation pose，便于保持视野；数学上不要求前后 joints 完全相同。相机在推进过程中可能看不到 tag，程序只在动作前后静止测量。一次测量收集 5 帧，并检查 joints 稳定性、重投影误差、平面姿态歧义及位置波动。时间戳来自 Mac，属于静止状态下的软件配对，不是硬件同步。

目前支持一个固定 tag 和一个经标定的 rail 区间。该 tag 必须在每次测量时可见；没有实现多 tag 地图或自动寻找 tag 的动作。程序丢失 tag 就记录失败并停止后续 stroke。

## 连接硬件后的一次性设置

### 1. 建立本机配置

```bash
cp config.example.json config.local.json
.venv/bin/goi-mac devices
```

在 `config.local.json` 填入明确的 arm `/dev/cu.…` serial port。`devices` 只列出端口，不打开设备。

Camera 有两个可选 backend；省略 `backend` 时仍使用原来的 webcam：

```json
"camera": {"backend": "webcam", "device": 0, "width": 1280, "height": 720}
```

Webcam 使用 AVFoundation，需要在 macOS 中允许启动程序的终端访问 camera。若使用机器人上的 K210，替换整个 `camera` 对象（端口仅为示例，重连后重新确认）：

```json
"camera": {
  "backend": "k210",
  "port": "/dev/cu.usbserial-2130",
  "width": 320,
  "height": 240,
  "quality": 80,
  "boot_wait_s": 6.0
}
```

K210 backend 复用仓库 `WristCam`，从独立 USB serial 请求 JPEG，不使用 AVFoundation，不依赖 ROS。`camera.port` 必须是已识别的 K210，不能与 arm `serial.port` 相同（包括同设备的 tty/cu 别名）。程序不自动猜测端口；不同的端口字符串也不能保证选对了设备。

`preview`、`capture` 和实际 `run` 都使用所选 backend。K210 `preview` **只打开 camera 串口，arm 串口保持关闭**。上游相机连接会临时中断 K210 demo、在 RAM 中载入拍照 helper、设置 QVGA/补光灯和串口波特率；可能重启 camera，但不刷固件、不写其文件或改变 ESP32 配置。启动握手需要几秒，退出会关闭 camera handle。

K210 返回原始 320×240 BGR 图，不自动 resize。换 camera/backend 后应重新采 intrinsics、hand–eye 与 rail 标定，不能沿用 webcam 的标定；分辨率不匹配会拒绝测量，但相同分辨率本身不能证明标定仍有效。camera mount/roll 关系仍以实物为准。

K210 按需拍新图，sequence 每张递增，timestamp 是 Mac 收到图像的 monotonic 时间，不是硬件曝光时间。它复用上游重试/重连逻辑；`frame` 的 timeout 会拒绝超时返回的图像，但不会强行中断正在执行的上游恢复。原有 `max_sample_bracket_s` 和 joint-stability 检查保持不变，慢拍照会失败，不会自动放宽标准。这是 backend 接入与离线验证，尚未验证完整实机测量/运动流程。

这个程序要求能读回实际角度的 serial-bus servos，以及仓库 `firmware/LeArm_ESP32_Arduino` 中支持 trajectory / motion-stop 的固件（115200 baud）。确认已经烧录对应固件后，才能将 `serial.firmware_extensions_confirmed` 改为 `true`。版本查询只能识别 servo 类型，不能验证这些扩展；程序不会自动烧录。

所有打开 arm serial 的命令，包括 `capture`，都可能因 USB/ESP32 reset 触发固件 homing，即使没有 `--execute`。首次连接时留出 homing 空间。`preview` 只开所选 camera（K210 会打开其 camera 串口）；`run` 不带 `--execute` 完全不打开硬件。

沿用的 link lengths 是 100 / 100 / 90 / 150 mm，定义见原仓库 `kinematics.py`。需要核对实际安装后的尺寸、joint directions、roll 正方向，以及桌面相对 FK 原点的 `motion.desk_z_m`；rail/carriage 垫高会改变桌面高度。示例接触参数为半径 220 mm、pitch −60°、向下预压 2 mm。它们是待实机确认的配置，不是已验证的接触几何或力控制。路径检查覆盖 joint limits、后侧 x fence、部分桌面间隙及插值采样，不包含完整 self-collision / 障碍物检测。

### 2. Camera intrinsics

```bash
.venv/bin/goi-mac preview --out calibration/chessboard
```

对真实 checkerboard 按 **S** 保存原始照片、**Q** 退出。至少 12 张，建议 15–25 张，覆盖不同图像区域、倾角和距离；保持拍摄分辨率和焦距不变。下面的 9×6 是 **inner corners**，20 mm 是示例方格边长，必须换成你的标定板数值：

```bash
.venv/bin/goi-mac intrinsics --images 'calibration/chessboard/*.png' \
  --cols 9 --rows 6 --square-mm 20 --out calibration/intrinsics.json
```

将配置中的 `intrinsics_file` 设置为 `calibration/intrinsics.json`。

### 3. 固定 tag 与 hand–eye calibration

```bash
.venv/bin/goi-mac tag --out calibration/tag.png
```

默认生成 AprilTag `36h11`, ID 0，使用 OpenCV ArUco detector 读取。打印后量取 **外侧黑色正方形的边长**，不包括白边，填入 `tag.size_m`，单位 m。示例是 50 mm，PNG 本身不保证打印尺寸。将 tag 贴在桌面或固定支架上，不要贴在移动底座上；选择在目标测量区间能从末端看到的位置，必要时用较大 tag 或缩短实验区间。尺子平行固定 rail，用来独立核对底座平移距离。

锁住 carriage，让底座和 tag 在整个 hand–eye 采集中都保持固定。相机固定在 wrist roll 后的刚体上。

```bash
.venv/bin/goi-mac capture --out calibration/handeye-session --execute
```

交互命令：

| 命令 | 作用 |
| --- | --- |
| `joints` | 显示实测角度，单位 degree |
| `pose b s e wp wr g` | 输入六个 degree 数值，顺序为 base / shoulder / elbow / wrist_pitch / wrist_roll / gripper；通过路径检查后运动 |
| `sample` | 静止后记录 tag、实测 joints、图像 |
| `observe` | 保存当前 joints 到 `observation.json` |
| `locate NAME` | 有 hand–eye 标定后，保存当前底座位置及图像 |
| `quit` | 退出并发送 stop |

不带 `capture --execute` 时，`pose` 只检查路径。采集至少 12 个、建议 15–25 个能看到 tag 的不同 arm poses，包含绕至少两个方向的明显转动；不要只改变 yaw。选取 joint poses 时避免桌面、相机线和机械臂碰撞。然后退出并求解：

```bash
.venv/bin/goi-mac handeye --samples calibration/handeye-session/samples.json \
  --out calibration/handeye.json
```

将 `handeye_file` 设为 `calibration/handeye.json`。拟合时检查 fixed-tag 一致性；通过残差阈值不代表达到真实毫米精度。用未参与拟合的几个 arm poses 做独立验证：底座仍固定，分别 `locate check_1` 等，比较保存的 `T_W_B` 平移是否稳定。若改变姿态就产生明显假位移，先检查尺寸、roll sign、tag 尺寸和相机安装。修改配置中的 roll sign 后需要重新采集/拟合，使标定元数据一致。

### 4. 教 observation pose 与 rail

启动新的 `capture` session。选择适合接触动作、回程且能看到 tag 的 observation pose，用 `observe` 保存。把 `observation_file` 指向该文件。程序不提供假定为安全的实机 observation pose；离线 demo 的姿态仅用于测试。

```bash
.venv/bin/goi-mac capture --out calibration/rail-session --execute
```

用 `locate rail_start` 保存一个 rail 位置。在停止动作后，手动沿 rail 移动 carriage，保持底座朝向和固定 tag 不变，再 `locate rail_end`。两个点至少相隔 100 mm，并位于机械可用范围内；不是让机器人撞到 end stop。测量时需要 tag 可见，arm pose 可以不同。尺子测出两个底座位置之间的距离。

```bash
.venv/bin/goi-mac teach-rail \
  --first calibration/rail-session/rail_start.json \
  --second calibration/rail-session/rail_end.json \
  --ruler-mm 300 --out calibration/rail.json
```

上面的 `300` 换成尺子实测距离，视觉与尺子差超过 5 mm 会拒绝。将 `rail_file` 设为 `calibration/rail.json`。正方向从 start 指向 end。运行前将 carriage 放回所教区间内部；默认每端留 20 mm margin，不能从 taught endpoint 直接启动 stroke。

配置文件中的 calibration 路径相对于配置文件目录；命令行 `--out` 相对于当前目录。每个 capture/run 输出目录必须是新的，避免覆盖实验。

## 开始实验

先预计算完整动作序列，不打开硬件：

```bash
.venv/bin/goi-mac run --strokes-mm=10,-10,20,-20
```

标定和现场条件确认后，先做一个 10 mm stroke：

```bash
.venv/bin/goi-mac run --strokes-mm=10 --execute --out runs/first-stroke
```

程序先读取实际 joints，移动到教过的 observation pose，然后测量/规划/执行/测量。这段准备动作同样是运动，需要现场观察。一个 stroke 通过后再跑批量：

```bash
.venv/bin/goi-mac run --strokes-mm=10,-10,20,-20 --execute --out runs/batch-01
```

默认最大单步 30 mm。`command_mm` 是理想接触几何对应的位移，滑动和变形会使真实位移不同。此版本记录 feedback，尚未自动训练或根据误差补推。

Ctrl+C / SIGTERM 会停止发送后续动作、发送固件 motion-stop，并尽量保存失败记录。USB 断开时 stop 无法送达，现有固件没有针对已上传轨迹的掉线 watchdog；软件 stop 也不等同于机械急停。首次实机运行需有人看护并可切断电源。

## 数据文件

| 文件 | 内容 |
| --- | --- |
| `trials.csv` | trial、simulation/hardware、UTC 开始时间、请求 mm、前后位置 mm、实测位移 mm、耗时、状态和错误 |
| `NNN-before/after.jpg` | 对应测量的最后一张原始相机图；demo 是标明 simulation 的生成图 |
| `NNN-before/after.json` | 底座 pose、实测 joints；硬件数据还包括每帧 tag corners、重投影误差及时间戳 |
| `NNN-plan.json` | 完整分段轨迹及 radian joint targets |
| `events.jsonl` | 动作开始、结束、失败事件 |
| `config.json` | 本次配置快照 |
| `calibration.json`, `rail.json`, `observation.json` | 硬件 run 使用的标定和 observation 快照 |

每个测量 burst 保存所有样本数值、最后一张图像，不录连续视频。缺失测量在 CSV 留空，不能当成 0 mm；失败 trial 保留错误并终止队列。数据按需备份，`runs/`、`calibration/`、本机配置和 `.venv/` 已加入 `.gitignore`。

## 验证范围

离线测试覆盖 FK/hand–eye、合成 AprilTag 图像恢复、正反 stroke 轨迹及串口打包、实测值与请求值分开记录、tag 丢失/越界/中断的失败记录，以及离线命令不打开硬件。Fake-camera 测试还覆盖 webcam 默认选择、K210 新帧/sequence、端口冲突、超时/分辨率拒绝、失败关闭、preview 不开 arm 和保留原有采样时间限制。它们不能证明真实 servo tracking、相机精度、接触不打滑或完整机械安全。

2026-12-10 的独立诊断已由用户在 Terminal 验证 ESP32 版本、六 servo position readback 与 ultrasonic telemetry（见 [检查报告](MAC_CHECK_20261210.md)）；本次 K210 backend 接入没有操作硬件，完整 native camera/测量/运动链路仍待实机验证。

实现参考：[OpenCV calibration / PnP / hand–eye](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)、[pySerial API](https://pyserial.readthedocs.io/en/latest/pyserial_api.html)，通信协议和几何以本仓库源码为准。
