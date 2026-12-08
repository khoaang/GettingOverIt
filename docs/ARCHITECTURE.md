# Architecture

## Hardware

- Hiwonder LeArm AI arm: bus servos on an ESP32 board. Our firmware is Hiwonder's PC control
  program with on-board trajectory playback and the ultrasonic sensor added (`firmware/`).
- Passive linear rail along the desk edge, with the arm's base on the carriage. The rail is open
  in the middle (a 10 cm channel) with a crossbar across it.
- Hiwonder ultrasonic sensor on the base, looking along the rail.
- Hiwonder K210 (WonderMV) camera on the wrist.

## Frames

- desk: fixed, the base frame with the carriage at rail position 0. x forward, y left, z up.
- base: moves with the carriage, along desk y.

## Localization

The ultrasonic sensor measures the distance to the end of the rail. That gives the rail position.
We read it after every set of push strokes.

## Perception

The wrist camera takes a photo and YOLO-World finds the pen or the bowl by name. We project each
pixel onto the desk using the camera model and the arm's forward kinematics (Labs 3 and 6), so we
can locate objects in the base frame from wherever the arm is. For the pen we also fit a line to
get its direction and width. YOLO-World doesn't know an AirPods case, so we also look for white
blobs whose footprint on the desk is the case's size; then the arm looks straight down on it and
takes its centre and long side from the outline. The charger (for now a phone) is found by name.

## Push stroke

1. Close the gripper into a pad and move it above the rail's channel, beside the base.
2. Lower the pad until it presses into the desk.
3. Sweep the pad along the rail. The pad stays planted, so the base slides the other way.
4. Lift the pad and return to the start pose.
5. Measure the new rail position and decide whether another stroke is needed.

## Planning

- Reachability: we solve inverse kinematics for every grasp before anything moves (Lab 5).
- Manipulability: we avoid poses near full extension, using Yoshikawa's measure sqrt(det(J J^T))
  (Lab 7). For our arm det J = r L2 L3 sin(elbow), and we use the elbow factor |sin(elbow)|.
- Transport: if the bowl is out of reach, we set the pen down part of the way, move the base, and
  pick the pen up again. Each spot and rail position is scored by base travel, manipulability,
  and how much is left to do from there.
- Grasp: the base lines up roughly with the pen and the wrist rolls the rest. The AirPods case is
  grasped with the base lined up so it is nearly straight ahead: the arm then reaches it 65-80 deg
  down and the wrist can roll the fingers square across its narrow side. From the side, at 45 deg,
  the grasp missed. It is let go 1 cm above the charger rather than pressed onto it.

## Throw

The ball is found by name and picked like the AirPods case: base lined up, placed by a look from
straight above. A person is found by name from a level camera, and the base turns to the middle of
them. The throw is one trajectory the board plays: the arm lifts the ball from low to high while
the base twists, every joint at about the servos' top speed (5 rad/s, so they keep up with the
command), and the gripper opens in the second half of the swing, where the ball carries furthest.
Most of the speed comes from the twist, which sends the ball off to the side of where the arm
points: so the base points away from the person, as far as its 90 deg limit allows. For someone
well to one side it lets go at 1.9 m/s, 43 deg up (about 0.5 m before drag); for someone straight
ahead, 1.2 m/s. Swings were searched over start and end poses that keep the arm off the desk and
clear of the fence behind the base.

## Motion

Every motion is timed by how far its busiest joint turns, so the arm moves at the same speed
everywhere. The board plays trajectories back with spline interpolation (Lab 7).
