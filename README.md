# Getting Over It

EECS/BioE/ME 106A/206A, Fall 2026 — Michael Li, Yucheng Yang, Marco Ma, Khoa Nguyen

We plan to build and program an autonomous desk assistant built using a purchased 6-DOF LeArm AI
robotic arm mounted on a passive linear rail along the edge of a desk. Instead of using a
motorized rail, the robot moves by pressing its gripper against the desk and pushing its base
along the rail. It then lifts, resets, and repeats, allowing the same arm to handle both movement
and desk tasks. This allows the robot to extend its reachable workspace without a motorized base.

Objectives:
- Achieve reliable locomotion along a passive linear rail using the arm's existing actuators.
- Localize the robot along the rail using camera feedback and/or odometry.
- Perform autonomous pick-and-place operations at different locations along the workspace.
- Coordinate locomotion and manipulation through motion planning and feedback control.
- Transport objects beyond the arm's normal reachable workspace using intermediate placements
  and repeated repositioning.

## Code structure

The communication between the arm and the webcam and other necessary modules is built in ROS 2.
OpenCV for AprilTag detection, YOLO for object detection, NumPy for numerical computations.

| Package | Nodes / modules |
|---|---|
| `arm_driver` | `driver_node`: subscribes to `/joint_command` and `/gripper_cmd`, publishes `/joint_states`. `kinematics`, `reachability`, `arm` (motion helpers) |
| `goi_perception` | `camera_node`, `localization_node` (publishes `/base_pose`, `/rail_position`, desk→base transform), `perception_node` (publishes `/object_poses`), `calibrate`, `wrist_cam` (end-effector camera: photos, AprilTags, object outline) |
| `goi_control` | `locomotion_node` (action `move_base`: repeats push strokes until \|x_b − x_target\| < ε), `manipulation_node` (actions `pick`, `place`), `task_planner` (action `transport`: reachability check, then reposition, pick, place), `fetch` (the same task as one script, using only the end-effector camera) |
| `goi_model` | system model, no ROS (see `docs/ARCHITECTURE.md`): PoE kinematics on the rail, push-stroke statics (`stroke_check`), rail EKF and simulator (`rail_sim`), K210 eye-in-hand camera and hand-eye calibration, push-stroke geometry, Rerun playback (`viz`) |
| `goi_interfaces` | messages and actions |
| `goi_bringup` | `config/` (driver, camera, rail, node parameters), `launch/robot.launch.py` |
| `host/` | `detector_server.py`: YOLO-World, HTTP on port 8091 (also takes end-effector photos). `viz.sh`: 3D playback (`goi_model.viz`) |
| `firmware/` | ESP32 firmware for the LeArm board (see `firmware/README.md`) |
| `tags/` | AprilTag 36h11 labels |

Push-stroke primitive (`locomotion_node`):
1. Move the gripper pad above a point on the desk ahead of the base.
2. Lower the pad to the calibrated desk height minus a small offset, so it presses into the desk.
3. Sweep the pad backward relative to the base. Because the pad stays planted, the base slides
   forward instead.
4. Lift the pad and return to the start pose.
5. Measure the base's new position with the overhead camera and decide whether another stroke
   is needed.

## Setup

ROS 2 Foxy (Ubuntu 20.04) with `cv_bridge`, `tf2_ros`, `python3-opencv`, `python3-serial`,
`python3-yaml`.

```
colcon build --symlink-install && source install/setup.bash
python3 -m pytest src/*/test
```

Detector (separate Python ≥ 3.9 environment with a GPU):
```
uv venv --python 3.12 host/.venv
uv pip install --python host/.venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python host/.venv/bin/python ultralytics "git+https://github.com/ultralytics/CLIP.git"
```

Before first use: set the serial port in `config/driver.yaml`, measure the rail in
`config/rail.yaml` (and the physical estimates in `config/model.yaml`), run `ros2 run goi_perception calibrate` with the carriage at the start of the
rail, and tune `desk_z` / `press` in `config/nodes.yaml`.

## Running

```
ros2 launch goi_bringup robot.launch.py
host/.venv/bin/python host/detector_server.py
```

Camera view: http://localhost:8080. Opening the serial port resets the board and the arm moves
to its home pose.

With only the end-effector camera (K210 on a USB-A port, an AprilTag flat on the desk at each end
of the rail, driver and detector running):
```
ros2 run goi_control fetch --where                    # rail position from the end tags
ros2 run goi_control fetch --place 0.20 0.45          # pick up the cube, place it at desk (x, y)
ros2 run goi_control fetch --pick pen --into bowl     # objects found by name
```

```
ros2 run goi_control single_stroke --dist 0.03 [--dry-run]
ros2 action send_goal --feedback /move_base goi_interfaces/action/MoveBase "{target: 0.30}"
ros2 action send_goal --feedback /pick goi_interfaces/action/Pick "{target: {x: 0.20, y: 0.05, z: 0.02}}"
ros2 action send_goal --feedback /transport goi_interfaces/action/Transport "{label: 'lime', place: {x: 0.20, y: 0.45, z: 0.0}}"
ros2 topic pub --once /motion_stop std_msgs/msg/Empty
```

Offline checks (no hardware):
```
ros2 run goi_model stroke_check [--pad-r 0.25 --pitch -50 --rail-force 2.0]
ros2 run goi_model rail_sim --eta 0.6 --target 0.4
```

3D playback of a simulated move_base in the Rerun viewer (host, no ROS, needs `uv`):
```
host/viz.sh --target 0.3 --eta 0.6
```
