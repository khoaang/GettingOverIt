// "A complete run": pick a step with the buttons under the 3D view; the view replays that step and
// the step's text and wrist-camera pictures show below.
// Positions and rail readings are from that run's log (~/goi_runs/2026-12-08_18-52-23); poses
// are the task code's (fetch.py). Desk frame, meters.
import * as THREE from 'three';
import { viewer, loadRobot, addProps, Player, strokes, D } from './robot.js';

const NEAR = (yaw) => ({ polar: [D(yaw), 0.12, 0.10, D(-60)] });    // LOOK_NEAR
const CLOSE = (yaw) => ({ polar: [D(yaw), 0.10, 0.06, D(-85)] });   // LOOK_CLOSE
const DOWN = (yaw, r) => ({ polar: [D(yaw), r, 0.10, D(-90)] });     // straight down over a find
const AT = (x, y, z) => ({ desk: [x, y, z, D(-90)] });               // fingertips at a desk point

const OPEN = -0.6, HOLD = -0.37, PAD = 0.15;   // gripper: open, round the 45 mm case, closed
const CASE0 = [0.184, 0.612, 0, D(23.5)];      // where it was first seen (and grasped)
const DOWN1 = [0.158, 0.452, 0, D(-26.9)];     // where it was set down nearer the charger
const ROLL2 = D(41);                           // wrist roll to line up with it for the second grasp
const CHARGER = [0.203, 0.270];                // charger middle, from the close-up
const ON = [0.196, 0.284, 0.012, D(-74)];      // set down on it: 0.7, 1.4 cm off
const ON1 = [0.198, 0.285, 0.012, D(-74)];          // after the first nudge (it hardly moved)
const ON2 = [0.2025, 0.275, 0.012, D(-74)];         // after the second
const hold = (d) => ({ d });
const sonar = [{ d: 0.4, beam: 1 }, hold(0.6), { d: 0.4, beam: 0 }];
const look = (arm, d = 0.6) => [{ d, arm }, hold(0.35)];

// Push on the case's side toward the charger's middle, fingertips 0.7 of its height up.
function nudge(from, to) {
  const dx = to[0] - from[0], dy = to[1] - from[1], n = Math.hypot(dx, dy) || 1, ux = dx / n, uy = dy / n;
  const z = 0.012 + 0.7 * 0.021, back = 0.032;
  const p0 = [from[0] - ux * back, from[1] - uy * back], p1 = [to[0] - ux * back, to[1] - uy * back];
  return [
    { d: 0.8, arm: AT(p0[0], p0[1], z + 0.04), grip: PAD },
    { d: 0.4, arm: AT(p0[0], p0[1], z) },
    { d: 0.7, arm: AT(p1[0], p1[1], z), kaseTo: to, linear: true },
    { d: 0.4, arm: AT(p1[0], p1[1], z + 0.04) },
  ];
}

const b1 = strokes(0.243, 5, 0.198), b2 = strokes(0.441, 2, 0.212), b3 = strokes(0.653, 2, -0.121), b4 = strokes(0.532, 1, -0.119);

const STEPS = [
  // 1. Where it is, and where the charger is.
  [{ d: 0, s: 0.243, arm: { home: true }, grip: PAD, kase: CASE0, glow: 0 }, hold(0.8), ...sonar,
    { d: 1.0, arm: NEAR(12) }, hold(1.6)],
  // 2. Looking round for the AirPods from here.
  [{ d: 0, s: 0.243, arm: NEAR(12), grip: PAD, kase: CASE0, glow: 0 },
    ...[60, 30, 0, -30, -60].flatMap((y) => look(NEAR(y))), ...[-60, -30, 0, 30, 60].flatMap((y) => look(CLOSE(y))), hold(0.6)],
  // 3. Pushing along to the next place to look from.
  [{ d: 0, s: 0.243, arm: CLOSE(60), grip: PAD, kase: CASE0, glow: 0 }, ...b1.segs,
    { d: 0.9, arm: { home: true } }, ...sonar, hold(0.5)],
  // 4. Found, and moving closer to it.
  [{ d: 0, s: 0.441, arm: { home: true }, grip: PAD, kase: CASE0, glow: 0 },
    ...[-60, -30, 0, 30].flatMap((y) => look(NEAR(y))), hold(0.6), ...look(DOWN(42, 0.204), 0.8), hold(0.8),
    ...b2.segs, ...b3.segs, { d: 0.9, arm: { home: true } }, ...sonar],
  // 5. Picking it up.
  [{ d: 0, s: 0.532, arm: NEAR(22), grip: PAD, kase: CASE0, glow: 0 }, hold(0.5), ...look(DOWN(25, 0.157), 0.8), hold(0.6),
    { d: 0.5, grip: OPEN }, { d: 0.8, arm: AT(0.184, 0.612, 0.06) }, { d: 0.6, arm: AT(0.184, 0.612, 0.012) },
    { d: 0.5, grip: HOLD }, { d: 0.7, arm: AT(0.184, 0.612, 0.08), kase: 'held' }, hold(1.2)],
  // 6. Setting it down nearer the charger, pushing over, and picking it up again.
  [{ d: 0, s: 0.532, arm: AT(0.184, 0.612, 0.08), grip: HOLD, kase: 'held', glow: 0 },
    { d: 1.4, arm: AT(0.158, 0.452, 0.06) }, { d: 0.6, arm: AT(0.158, 0.452, 0.012) },
    { d: 0.5, grip: OPEN, kase: DOWN1 }, { d: 0.6, arm: AT(0.158, 0.452, 0.08) },
    ...b4.segs, ...look(NEAR(11), 1.0), hold(0.6),
    { d: 0.6, arm: AT(0.158, 0.452, 0.06), grip: OPEN, roll: ROLL2 }, { d: 0.6, arm: AT(0.158, 0.452, 0.012) },
    { d: 0.5, grip: HOLD }, { d: 0.7, arm: AT(0.158, 0.452, 0.08), kase: 'held' }, hold(1.0)],
  // 7. Onto the charger.
  [{ d: 0, s: 0.413, arm: AT(0.158, 0.452, 0.08), grip: HOLD, roll: ROLL2, kase: 'held', glow: 0 },
    { d: 1.6, arm: AT(ON[0], ON[1], 0.07) }, hold(0.6), { d: 0.7, arm: AT(ON[0], ON[1], 0.026) },
    { d: 0.5, grip: OPEN, kase: ON }, { d: 0.6, arm: AT(ON[0], ON[1], 0.08) },
    { d: 0.8, arm: { polar: [D(-35), 0.15, 0.08, D(-90)] }, grip: PAD, roll: 0 }, hold(1.4)],
  // 8. Nudging it to the middle until it charges.
  [{ d: 0, s: 0.413, arm: { polar: [D(-35), 0.15, 0.08, D(-90)] }, grip: PAD, kase: ON, glow: 0 }, hold(0.6),
    ...nudge(ON, ON1), { d: 0.8, arm: { polar: [D(-35), 0.15, 0.08, D(-90)] } }, hold(0.5),
    ...nudge(ON1, ON2), { d: 0.8, arm: { polar: [D(-35), 0.15, 0.08, D(-90)] } }, { d: 0.6, glow: 1 }, hold(2.0)],
];
// Where the view looks during each step (desk x, y).
const FOCUS = [[0.1, 0.3], [0.1, 0.3], [0.05, 0.36], [0.1, 0.5], [0.12, 0.56], [0.12, 0.48], [0.12, 0.36], [0.15, 0.32]];

const box = document.getElementById('run-view');
const bar = document.querySelector('.run-progress i');
const run = box.closest('.run');
const steps = [...run.querySelectorAll('.run-steps .step')];
const dots = steps.map((el, i) => {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'button is-small'; b.textContent = i + 1; b.title = el.querySelector('h4').textContent;
  run.querySelector('.run-dots').append(b);
  return b;
});
let step = 0;
let onStep = () => {};
function choose(i) {
  step = Math.max(0, Math.min(steps.length - 1, i));
  steps.forEach((el, k) => el.classList.toggle('active', k === step));
  dots.forEach((b, k) => b.classList.toggle('is-dark', k === step));
  run.querySelector('[data-go="-1"]').disabled = step === 0;
  run.querySelector('[data-go="1"]').disabled = step === steps.length - 1;
  onStep(step);
}
dots.forEach((b, i) => b.addEventListener('click', () => choose(i)));
run.querySelectorAll('[data-go]').forEach((b) => b.addEventListener('click', () => choose(step + Number(b.dataset.go))));
run.classList.add('ready');
choose(0);

const v = viewer(box, { camera: [0.42, 0.5, 0.75], target: [-0.1, 0.06, 0.1] });
v.whenVisible(async () => {
  const robot = await loadRobot(box.dataset.src);
  v.scene.add(robot.root);
  const props = addProps(robot);
  props.charger.position.copy(robot.deskToModel(...CHARGER));
  const player = new Player(robot, props, STEPS[step]);
  let t = 0;
  const focus = new THREE.Vector3(), want = new THREE.Vector3();
  const focusOf = (i) => {
    robot.root.updateMatrixWorld(true);
    return robot.n.robot.localToWorld(robot.deskToModel(FOCUS[i][0], FOCUS[i][1], 0.08));
  };
  focus.copy(focusOf(step)); want.copy(focus);
  v.controls.target.copy(focus);
  v.camera.position.copy(focus).add(new THREE.Vector3(0.36, 0.36, 0.76));
  onStep = (i) => { player.set(STEPS[i]); t = 0; want.copy(focusOf(i)); };

  v.frame = (dt) => {
    t += dt;
    if (t > player.length + 1.5) t = 0;           // replay the step after a pause
    player.show(t);
    bar.style.width = `${100 * Math.min(1, t / player.length)}%`;
    robot.wobble(dt);
    const d = want.clone().sub(focus).multiplyScalar(Math.min(1, dt * 2));
    focus.add(d); v.controls.target.add(d); v.camera.position.add(d);
  };
  box.classList.add('loaded');
});
