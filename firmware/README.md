# Firmware

`LeArm_ESP32_Arduino/` is our version of Hiwonder's "04 PC Software Control Program" (from
`Basic_Development_Course.zip` on docs.hiwonder.com/projects/LeArm_AI). It starts straight in
USB control mode and talks the `0x55 0x55 len cmd params` protocol that the driver uses, at
**115200 baud** (Hiwonder's original runs at 9600).

## What we added

The main addition is on-board trajectories: the computer sends a list of waypoints once, and the
board plays them back smoothly. Streaming single moves from the computer was too jerky.

| Cmd | Name | Parameters | What it does |
|---|---|---|---|
| 14 | `APP_SERVOS_TORQUE` | `count, [id, on]...` | Makes servos limp or stiff; any move turns torque back on |
| 15 | `APP_TRAJ_CLEAR` | - | Starts a new trajectory from the current positions |
| 16 | `APP_TRAJ_APPEND` | `count, [dt_ms, pos1..pos6]...` | Adds waypoints (up to 128) |
| 17 | `APP_TRAJ_START` | - | Plays it, interpolated (Catmull-Rom) at 50 Hz |
| 18 | `APP_JOINT_VEL` | `vel1..vel6` | Moves at set speeds; stops 300 ms after the last command |
| 19 | `APP_MOTION_STOP` | - | Stops any trajectory or velocity motion where it is |
| 20 | `APP_DISTANCE_READ` | - | Distance from the ultrasonic sensor (I2C 0x77), mm; 0xFFFF if it doesn't answer |

The base servo may go a little past +-90 deg (117-883 instead of 125-875), so the driver can make
up for it stopping short under load (`base_trim_left` in `driver.yaml`). A trajectory sent as
several packets can overflow the board's 256-byte serial buffer, so `fetch` keeps each one to 16
points (one packet).

Hiwonder's own commands still work (1 version, 3 move, 12 reset, 13 read all servos). Reading
servo positions while a trajectory plays stalls the board, so the driver doesn't. There's also a
small include fix in `src/PS2/PS2_CTL.cpp` so the sketch builds on Linux.

## Building and flashing

You'll need ESP32 core 2.x and Hiwonder's `LeArm_Kinematics_lib` in `~/Arduino/libraries`. Stop
the driver first, since only one program can use the serial port. Flashing resets the board,
and the arm moves to its home pose.

```
arduino-cli core install esp32:esp32@2.0.17
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/LeArm_ESP32_Arduino
arduino-cli upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32 firmware/LeArm_ESP32_Arduino
```
