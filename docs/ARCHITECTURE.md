# Architecture

Running instructions are in `README.md`.

## Hardware

- LeArm AI, ESP32 board, 6 bus servos at 115200. Hiwonder lists LX-225 x2 + HTS-25L x3 (25 kg.cm
  stall) and HTS-16H x1 (16 kg.cm); which joint has which is unconfirmed. Servos report position,
  voltage and temperature, not load.
- Passive linear rail along the desk edge, base on the carriage.
- Overhead webcam: carriage AprilTag + YOLO-World objects.
- K210 (WonderMV) on the wrist and a WonderEcho voice module. Not connected in software yet.

## Frames

- desk: fixed, = base frame at calibration with the carriage at s = 0. x forward, y left, z up.
- base: arm frame on the carriage. base_pose = (x, y, yaw) in desk.
- tool: fingertips, z out of the fingers. Equal to desk at q = 0.
- k210: OpenCV convention (z optical axis, x right, y down), X = g_tool_cam.

## Model (`goi_model`, no ROS)

### Kinematics

PoE in the desk frame, q = (s, base, shoulder, elbow, wrist_pitch, wrist_roll):

    g(q) = exp(xi_rail s) exp(xi_1 th_1) ... exp(xi_5 th_5) g0

| joint | w | through |
|---|---|---|
| rail (passive) | prismatic along rail dir | |
| base | +z | origin |
| shoulder | +y | (0, 0, L1) |
| elbow | -y | (0, 0, L1+L2) |
| wrist pitch | -y | (0, 0, L1+L2+L3) |
| wrist roll | +z (sign not checked) | origin |

g0 has the arm straight up, L = 10, 10, 9, 15 cm. Angles follow the driver, so joint_states can be
used directly. Tested against `arm_driver.kinematics.fk` and finite-difference Jacobians. IK stays
closed-form in `arm_driver`.

### Push stroke statics

With the pad planted the desk pushes on it with f = N z + F t (t = travel direction). Quasi-static:

- F = rail resistance (`contact.rail_force`, measure it)
- no slip: F <= mu N
- tau = -J_tip^T f - sum(J_i^T m_i g), |tau_j| <= derate * stall_j

tau is affine in N, so each joint gives an interval for N. `stroke_check` intersects them along
the stroke. Current estimates (mu 0.5, 1 N rail, half stall): N between 2 and 7.6 N, up to ~3.7 N
of rail friction. The base yaw servo takes the push (F * r). N comes from `press`, not commanded
directly.

### Rail EKF

State (s, eta), eta = carriage motion per meter of commanded stroke. Predict s += eta u, update
with the tag rail_position (sigma 2 mm), 4 sigma outlier gate. `next_stroke` = err / eta.
`rail_sim` runs move_base against a rail with slip, tag dropouts and misdetections. Small gain
over the plain loop (3.9 vs 4.5 strokes for 10 cm at eta 0.6). Not used by `locomotion_node` yet.

### K210

g_desk_cam = g(q) X. `project` and `pixel_to_desk` (ray / plane intersection) convert between
desk points and K210 pixels. X and the intrinsics in `model.yaml` are guesses: calibrate the
intrinsics with a checkerboard, then solve X with `hand_eye` (Park & Martin, AX = XB) from >= 3
views of a fixed tag.

### Visualization

`host/viz.sh` plays a simulated move_base in Rerun: arm, carriage, pad force, K210 view, EKF.

## TODO

- Servo model per joint; measure rail force, mu_pad, link masses.
- K210 link to the PC: through the ESP32 (new firmware command) or its own USB serial.
- EKF in `locomotion_node`; check the wrist roll sign.
