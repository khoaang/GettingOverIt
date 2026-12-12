// The 3D view under Hardware: the arm walks itself along the rail and back, the way it moves
// between stations (drag to turn the view).
import { viewer, loadRobot, Player, strokes } from './robot.js';

const box = document.getElementById('robot-view');
const v = viewer(box, { camera: [0.5, 0.42, 0.78], target: [0, 0.1, 0] });

v.whenVisible(async () => {
  const robot = await loadRobot(box.dataset.src);
  v.scene.add(robot.root);
  const there = strokes(0.36, 3, 0.2), back = strokes(there.s, 3, -0.2);
  const player = new Player(robot, null, [
    { d: 0, s: 0.36, arm: { home: true } },
    { d: 1.2 },
    ...there.segs,
    { d: 1.0, arm: { home: true } },
    { d: 0.8 },
    ...back.segs,
    { d: 1.0, arm: { home: true } },
  ]);
  let t = 0;
  v.frame = (dt) => {
    t = (t + dt) % player.length;
    player.show(t);
    robot.wobble(dt);
  };
  box.classList.add('loaded');
});
