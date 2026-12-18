# Getting Over It

EECS/BioE/ME 106A/206A, Fall 2026 - Michael Li, Yucheng Yang, Marco Ma, Khoa Nguyen

![Getting Over It with Bennett Foddy](https://media.giphy.com/media/WS5CuBNfCnOd9NLA0W/giphy.gif)

The project is named after *Getting Over It with Bennett Foddy*, where a man in a pot pulls himself
up a mountain with a hammer. Our arm gets along its rail in much the same way.
([via GIPHY](https://giphy.com/gifs/jumpscare-jump-scare-WS5CuBNfCnOd9NLA0W))

We built and programmed an autonomous desk assistant using a purchased 6-DOF LeArm AI robotic arm
mounted on a passive linear rail along the edge of a desk. Instead of using a motorized rail, the
robot moves by pressing its gripper against the desk and pushing its base along the rail. It then
lifts, resets, and repeats, allowing the same arm to handle both movement and desk tasks. This
allows the robot to extend its reachable workspace without a motorized base.

The robot moves itself along the rail, pushing and pulling. Since there is no external position
sensing, we use an ultrasonic sensor aligned with the base plate to find the distance to the end
plate. It has a high task success rate on placing objects onto targets outside of its reach.

Our demo is to find a pair of (probably uncharged, low battery) AirPods on a desk, and place them
onto a wireless charger. Our initial task involved a pen, which goes into a pen holder anywhere
along the rail.

![The arm on its rail, with the AirPods case charging on the wireless charger](report/media/charging.jpg)

## Code structure

The laptop has 3 programs which are running. There is a ROS 2 driver node, which uses the arm's
serial port to communicate back and forth. There's a task script, fetch, which handles grabbing
objects, sending joint trajectories to the driver, and reading back the sonar distance. Fetch also
reads the wrist camera over USB serial, and sends each photo to the detector server. The detector
is run outside of ROS, since Foxy's Python is older than the Python needed for YOLO's PyTorch.

| Package | Modules |
|---|---|
| `arm_driver` | `driver_node` (publishes `/joint_states`, `/rail_distance`, subscribes to `/joint_command`), `kinematics`, `reachability`, `arm` (motion helpers) |
| `goi_perception` | `wrist_cam` (wrist camera photos, pixel to desk), `rail` (frames) |
| `goi_control` | `fetch` (the task), `charge` (AirPods case to the charger), `planning` (push strokes), `objects` (grasping), `memory`, `record` |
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
ros2 run goi_control tidy           # = fetch --pick pen --into holder
ros2 run goi_control charge         # = fetch --pick airpods --onto charger, then a pumped fist (dance: false in fetch.yaml for none)
```

The K210's screen shows a live view while a run is going.

Opening the serial port resets the board and the arm moves to its home pose. We log everything
during a run, including photos, YOLO detections, grasps, and sonar readings, in `~/goi_runs/`.
