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

The wrist camera takes a photo and YOLO-World finds the pen or the pen holder (as "open box") by name. We project each
pixel onto the desk using the camera model and the arm's forward kinematics (Labs 3 and 6), so we
can locate objects in the base frame from wherever the arm is. A container's width comes from
the left and right edges of its box, projected onto the plane of its rim (its height is set in
fetch.yaml: a top-down picture doesn't show it). The pen holder is tall enough that its top runs
off the top of the picture from every look pose; then we take its middle from the bottom edge of
its box, where its front meets the desk, plus half its known width. For the pen we also fit a line to
get its direction and width. YOLO-World doesn't know an AirPods case, so we also look for white
blobs whose footprint on the desk is the case's size; then the arm looks straight down on it and
takes its centre and long side from the outline. The charger, a black puck, is asked for as
"black disc": "wireless charger" scores a phone higher than the charger.

## Push stroke

1. Close the gripper into a pad and move it above the rail's channel, beside the base.
2. Lower the pad until it presses into the desk (9 mm past it pushing, 16 mm pulling). It comes
   down already moving the way the stroke goes; straight down, digging in shoved the base back.
3. Sweep the pad 10 cm along the rail. The pad stays planted, so the base slides the other way.
   A stroke that crosses the crossbar's edge is planted at the bar's height.
4. Lift the pad and return to the start pose.
5. Measure the new rail position and decide whether another stroke is needed.

## Planning

- Reachability: we solve inverse kinematics for every grasp before anything moves (Lab 5). The
  base stops within about 2 cm of where it is sent, so a rail position is only chosen for a
  grasp if the grasp still works, and is within 24 cm, 2 cm either side of it.
- Manipulability: we avoid poses near full extension, using Yoshikawa's measure sqrt(det(J J^T))
  (Lab 7). For our arm det J = r L2 L3 sin(elbow), and we use the elbow factor |sin(elbow)|.
- Transport: if the pen holder is out of reach, we set the pen down part of the way, move the base, and
  pick the pen up again. Each spot and rail position is scored by base travel, manipulability,
  and how much is left to do from there. Every set-down must be at least 5 cm closer to the goal
  than where the object was picked up (any closer at all if nothing is 5 cm closer), and only where
  the pick-up planner will accept it. It stays 18 cm from a pen holder (off the rim) but only 8 cm from
  the charger's middle. If nothing gets it closer but the goal is in reach, it drops from there.
- Dropping in: the pen is let go 14 cm up, at least 7 cm above the rim, 3 cm short of the
  middle toward the rail but no more than a quarter of the width seen. A pen is longer than a
  pen holder is wide, so held level it can still land across the rim.
  So it is let go as upright as the arm can hold it there: straight up 27-28 cm out, leaning
  10-20 deg 23-26 cm out. Held up high the arm isn't at full stretch, so an upright drop may be
  up to 29 cm out (other drops 26).
- Grasp: the base lines up roughly with the pen and the wrist rolls the rest. The AirPods case is
  grasped with the base lined up so it is nearly straight ahead: the arm then reaches it 65-80 deg
  down and the wrist can roll the fingers square across its narrow side. From the side, at 45 deg,
  the grasp missed. It is let go 1 cm above the charger rather than pressed onto it.
- Aiming at the charger: just before letting go, from where the base stands, the arm looks at the
  charger from the steepest pose that keeps it clear of the held case (65-75 deg down; the camera
  can't reach straight down). The dark outline is projected onto the plane of the charger's top and
  a circle of its radius is fitted with RANSAC. Two looks agreed to 3 mm. The detector's box
  scattered 2-7 cm between runs, and the drop also absorbed any error in the rail position. White
  is left out of the threshold, so the held case doesn't hide the charger.
- Centering: charging wants the case within about a centimetre of the middle. After letting go,
  one picture shows both the charger's rim and the case, and the case's offset from the middle is
  taken from that picture alone, so what the camera and arm get wrong mostly cancels (it repeats
  to 1 mm). Measured from two separate looks it was 1-2 cm out. The look keeps all of the
  charger and a margin round it in view, since the case can stick out past its rim; if that
  picture gives nothing, the ordinary look toward it is tried. The charger's ring glowing green
  means it is charging: that ends it, wherever the case sits (the glow also hides the rim).
  A run that starts with the case not in the gripper looks at the charger first: if it already
  glows, the case is left where it is.
- Nudge: 0.8-3 cm off, the closed fingertips come down beside the case on the side away from the
  middle, about 1.5 cm up its side (plus a centimetre for the arm's sag there), and push it the offset across; then it looks again (up to two
  pushes). The fingertip lands only to about a centimetre, so a push can go short or long; the
  look after each takes care of that. Still off, or more than 3 cm off, the case is picked up and
  set down again (at most twice), aimed the other way by the offset so far, and grasped 5 mm
  above its middle (steeply, it sometimes went in too deep). That offset is
  remembered for the next run's first drop: it is much the same every time (the arm sags).
- Letting go on the charger: held at the tilt it was gripped at, 3 mm above the charger, fingers
  opened slowly and still a moment before lifting. Tilted the other way and let go from 1 cm, it
  landed on an edge and slid. On the charger, the case is taken to sit 1 cm higher, both where it
  is seen and where it is gripped.
- Faults: the K210 now and then stops sending pictures until it is interrupted. After one missed
  picture (1.2 s) it is interrupted back to its prompt, then if need be reconnected.

## Throw

The ball is found by name and picked like the AirPods case: base lined up, placed by a look from
straight above. A person is found by name from a level camera, and the base turns to the middle of
them. The throw is one trajectory the board plays, the arm swinging in its plane with every joint
flat out. Overhand, it leans back (forearm folded back, wrist cocked; the driver's fence is 20 cm
behind the base for it) and shoulder, elbow and wrist whip forward together, the gripper opening
early, while the fingertips are still heading up (about 23 deg); underhand, the arm scoops up and forward
and opens halfway, about 57 deg up. The wrist rolls so the fingers close square to the throw, and
the gripper is told to open about 120 ms after the command passes the release point: the servos
trail it. Swings were searched over start and end poses that keep the arm off the desk and clear
of the fence behind the base. (Twisting the base adds speed, but sends the ball off sideways.)

## Motion

Every motion is timed by how far its busiest joint turns, so the arm moves at the same speed
everywhere. The board plays trajectories back with spline interpolation (Lab 7).
