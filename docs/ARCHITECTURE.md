# Architecture

Running instructions are in `README.md`.

## Hardware

- LeArm AI, ESP32 board, 6 bus servos at 115200. Hiwonder lists LX-225 x2 + HTS-25L x3 (25 kg.cm
  stall) and HTS-16H x1 (16 kg.cm); which joint has which is unconfirmed. Servos report position,
  voltage and temperature, not load.
- Passive linear rail along the desk edge, base on the carriage.
- Overhead webcam: no longer used. The nodes written for it (`camera_node`, `localization_node`,
  `perception_node`, `calibrate`) are still in `goi_perception`.
- K210 (WonderMV) on the wrist, on its own USB serial (USB-A port or a hub). Used as the
  end-effector camera by `fetch`. WonderEcho voice module, not connected in software yet.

## Frames

- desk: fixed, = base frame at calibration with the carriage at s = 0. x forward, y left, z up.
- base: arm frame on the carriage. base_pose = (x, y, yaw) in desk.
- camera (K210): on top of the gripper, 4.5 cm above the line of the fingers and 10 cm behind the
  fingertips, looking along them. It sits behind the wrist roll joint (`wrist_cam.Eye`).

## Fetch

`goi_control/fetch.py` runs the whole task with only the end-effector camera. `wrist_cam` takes
320x240 photos from the K210 over serial (about 0.25 s each) and the detection runs on the PC.

- Localization: an AprilTag at each end of the rail. The base is always between them, so one
  sighting gives the rail position. Between sightings we use stroke odometry (eta x stroke).
- Perception: the cube by color, other objects by name with YOLO-World. Pixels are projected onto
  the desk plane, so objects are located in the base frame from wherever the arm is.
- Locomotion: continuous push gait (plant, push, lift, return as one trajectory). 12 cm strokes at
  a 1.0 s cycle gave about 7 cm/s with eta around 0.6.
- Manipulation: the base moves to where the object is roughly lined up with the gripper and the
  wrist rolls the rest. The grip is set from the object's width in the photo.
- Transport: the gripper is also the push pad, so the object is set down toward the goal, the
  base moves past it, and it is picked up again.

## TODO

- `fetch`: carrying a pen over more than one hop does not work yet (it has to be gripped near its
  middle); pen detection is unreliable at 320x240.
- `task_planner` moves the base while holding the object. It needs the set-down step from `fetch`.
- The continuous gait in `locomotion_node`.
