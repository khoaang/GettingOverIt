# Getting Over It

EECS/BioE/ME 106A/206A, Fall 2026 - Michael Li, Yucheng Yang, Marco Ma, Khoa Nguyen

We built and programmed an autonomous desk assistant using a purchased 6-DOF LeArm AI robotic arm
mounted on a passive linear rail along the edge of a desk. Instead of using a motorized rail, the
robot moves by pressing its gripper against the desk and pushing its base along the rail. It then
lifts, resets, and repeats, allowing the same arm to handle both movement and desk tasks. This
allows the robot to extend its reachable workspace without a motorized base.

Objectives:
- Achieve reliable locomotion along a passive linear rail using the arm's existing actuators.
- Localize the robot along the rail using an ultrasonic sensor.
- Perform autonomous pick-and-place operations at different locations along the workspace.
- Coordinate locomotion and manipulation through motion planning and feedback control.
- Transport objects beyond the arm's normal reachable workspace using intermediate placements
  and repeated repositioning.

Demos: find a pen on the desk and drop it into a bowl anywhere along the rail; put an AirPods
case on the wireless charger.

## Code structure

The arm driver is built in ROS 2. OpenCV and YOLO-World for object detection with a camera on the
wrist, NumPy for numerical computations.

| Package | Modules |
|---|---|
| `arm_driver` | `driver_node` (publishes `/joint_states`, `/rail_distance`, subscribes to `/joint_command`), `kinematics`, `reachability`, `arm` (motion helpers) |
| `goi_perception` | `wrist_cam` (wrist camera photos, pixel to desk), `rail` (frames) |
| `goi_control` | `fetch` (the task), `charge` (AirPods case to the charger), `throw` (ping-pong ball at a person), `planning` (push strokes), `objects` (grasping), `memory`, `record` |
| `goi_bringup` | `config/` (driver, fetch, rail), `launch/robot.launch.py` |
| `host/` | `detector_server.py`: YOLO-World, HTTP on port 8091 |
| `firmware/` | ESP32 firmware for the LeArm board (see `firmware/README.md`) |
| `report/` | Project report page |

How it works: `docs/ARCHITECTURE.md`.

## Setup

ROS 2 Foxy (Ubuntu 20.04) with `python3-opencv`, `python3-serial`, `python3-yaml`.

```
colcon build --symlink-install && source install/setup.bash
python3 -m pytest src/*/test
```

Detector (separate Python >= 3.9 environment with a GPU):
```
uv venv --python 3.12 host/.venv
uv pip install --python host/.venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python host/.venv/bin/python ultralytics "git+https://github.com/ultralytics/CLIP.git"
```

Before first use: set the serial port in `config/driver.yaml` and measure the rail in
`config/rail.yaml`.

## Running

```
ros2 launch goi_bringup robot.launch.py
host/.venv/bin/python host/detector_server.py
ros2 run goi_control fetch --pick pen --into bowl
ros2 run goi_control charge         # = fetch --pick airpods --onto charger, then a raised fist (dance: false in fetch.yaml for none)
ros2 run goi_control throw          # find the ping-pong ball, pick it up, throw it at a person
```

`throw` swings fast: whoever it throws at stands out of the arm's reach, a metre or so off. It
throws overhand, winding up by leaning back, so keep 20 cm behind the base clear (the driver's
`min_x` fence is set to that); `throw --under` lobs it underhand. `--pick cube` throws the foam
cube. `throw --plan` prints the throw without moving; `throw --release 20` lets go 20 ms later
(negative: earlier).

The K210's screen shows a live view while a run is going.

Opening the serial port resets the board and the arm moves to its home pose. Each run is
recorded in `~/goi_runs/`.

## Mac native experiments

[`mac_native/README.md`](mac_native/README.md) describes a separate, ROS-free Python runner
for bounded rail strokes, calibrated wrist-camera displacement measurements and automatic
CSV/image logging. It includes hardware-free planning and simulation, plus an optional K210
USB-serial camera backend. It does not replace the ROS `fetch` / `charge` demos.
Real motion and camera localization still require hardware checks and calibration; the runner
does not flash firmware. See [`mac_native/MAC_CHECK_20261210.md`](mac_native/MAC_CHECK_20261210.md)
for the hardware validation limits.
