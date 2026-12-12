// The robot for the report page's 3D views: loads media/robot.glb, poses the arm by inverse
// kinematics (the same closed form as arm_driver/kinematics.py, with the model's link lengths),
// adds the desk props, and plays timelines of poses.
//
// Units: desk positions in meters, in the desk frame of config/rail.yaml (x forward, y along the
// rail, z up from the desk). Inside the model everything is in millimeters.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

const RAIL_MID = 0.47;     // desk y of the middle of the rail (it runs from 0.075 to 0.865)
const ARM_ZERO = 0.015;    // the arm's z = 0 is this far above the desk (table_z, desk_z in fetch.yaml)
export const D = (deg) => (deg * Math.PI) / 180;

// ---------------------------------------------------------------------------------------------
// Viewer: renderer, lights, camera, orbit controls, ground shadow. Draws only while on screen.

export function viewer(box, { camera: cam = [0.5, 0.42, 0.78], target = [0, 0.1, 0], autoRotate = false } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  box.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 20);
  camera.position.set(...cam);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...target);
  controls.enableDamping = true;
  controls.autoRotate = autoRotate;
  controls.autoRotateSpeed = 0.6;
  controls.minDistance = 0.15;
  controls.maxDistance = 2.5;
  controls.maxPolarAngle = Math.PI / 2 - 0.05;
  controls.enableZoom = false;                     // the page scrolls; zoom with ctrl/pinch instead
  renderer.domElement.addEventListener('wheel', (e) => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    controls.enableZoom = true;
  }, { passive: false });
  renderer.domElement.addEventListener('pointerdown', () => { controls.autoRotate = false; });

  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(0.6, 1.4, 0.8);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -0.7, right: 0.7, top: 0.7, bottom: -0.7, near: 0.1, far: 4 });
  sun.shadow.bias = -0.0005;
  scene.add(sun);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.ShadowMaterial({ opacity: 0.15 }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.0005;
  ground.receiveShadow = true;
  scene.add(ground);

  function resize() {
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    renderer.setSize(box.clientWidth, box.clientHeight, false);
    camera.aspect = box.clientWidth / box.clientHeight;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(box);

  let visible = false;
  const onShow = [];
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible) onShow.splice(0).forEach((f) => f());
  }, { rootMargin: '400px' }).observe(box);

  const clock = new THREE.Clock();
  let acc = 0;
  const v = {
    renderer, scene, camera, controls,
    whenVisible: (f) => (visible ? f() : onShow.push(f)),
    frame: null,                                    // set by the caller: (dt) => {}
  };
  renderer.setAnimationLoop(() => {
    acc += clock.getDelta();
    if (!visible || acc < 1 / 30) return;          // 30 fps is plenty for this
    const dt = Math.min(acc, 0.1); acc = 0;
    if (v.frame) v.frame(dt);
    controls.update();
    renderer.render(scene, camera);
  });
  return v;
}

// ---------------------------------------------------------------------------------------------
// The robot and its arm.

const draco = new DRACOLoader().setDecoderPath('https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/libs/draco/gltf/');

export function loadRobot(url) {
  return new Promise((resolve, reject) => {
    new GLTFLoader().setDRACOLoader(draco).load(url, (gltf) => {
      gltf.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
      resolve(new Robot(gltf.scene));
    }, undefined, reject);
  });
}

class Robot {
  constructor(root) {
    this.root = root;
    const n = (name) => root.getObjectByName(name);
    this.n = {};
    for (const k of ['robot', 'carriage', 'arm', 'yaw', 'shoulder', 'elbow', 'wrist', 'roll', 'tip',
      'gear_L', 'gear_R', 'idler_L', 'idler_R', 'finger_L', 'finger_R', 'pupil_L', 'pupil_R']) this.n[k] = n(k);
    const p = (k) => this.n[k].position;

    // Link geometry from the model's own joint positions (mm). Angles are of each link from
    // horizontal, toward the front, as in kinematics.py.
    this.plate = p('arm').z;
    this.sh = new THREE.Vector2(p('shoulder').x, p('shoulder').z);
    const up = new THREE.Vector2(p('elbow').x, p('elbow').z);
    const fore = new THREE.Vector2(p('wrist').x, p('wrist').z);
    const tool = new THREE.Vector2(p('roll').x + p('tip').x, p('roll').z + p('tip').z);
    this.L = [up.length(), fore.length(), tool.length()];
    this.rest = [Math.atan2(up.y, up.x), Math.atan2(fore.y, fore.x), Math.atan2(tool.y, tool.x)];

    // Gripper linkage, at rest (roll frame).
    this.grip0 = {};
    for (const s of ['L', 'R']) {
      this.grip0[s] = { gear: p('gear_' + s).clone(), finger: p('finger_' + s).clone() };
    }
    this.pupils = ['pupil_L', 'pupil_R'].map((k) => ({ o: this.n[k], home: p(k).clone(), p: [0, -2], v: [0, 0] }));
    this.lastS = null; this.lastV = 0; this.lastYaw = 0; this.lastW = 0;
  }

  // Desk point (m) -> the robot frame the props live in (mm).
  deskToModel(x, y, z = 0) { return new THREE.Vector3(x * 1000, (y - RAIL_MID) * 1000, z * 1000); }

  // Fingertip target -> absolute link angles. `t` is {yaw, r, z, pitch}: r and z in the arm's frame
  // (mm, z up from the carriage plate). Out of reach, the arm stretches toward it.
  ik({ yaw, r, z, pitch }) {
    const [L2, L3, L4] = this.L;
    // If the pitch asked for is out of reach, the nearest one in [-90, 0] deg that works, much as
    // kinematics.ik does.
    const cosElbow = (p) => {
      const a = r - L4 * Math.cos(p) - this.sh.x, b = z - L4 * Math.sin(p) - this.sh.y;
      return (a * a + b * b - L2 * L2 - L3 * L3) / (2 * L2 * L3);
    };
    let tp = pitch;
    // Keep the elbow a little bent (not fully straight), where the joint angles jump around.
    const ok = (p) => p >= -Math.PI / 2 && p <= 0 && Math.abs(cosElbow(p)) <= 0.97;
    for (let k = 1; !ok(tp) && k <= 90; k++) {
      for (const sgn of [1, -1]) {
        const p = pitch + sgn * D(k);
        if (!ok(p)) continue;
        // Narrow down to the edge of what is reachable, so the pitch changes smoothly with the
        // target instead of in whole-degree steps.
        let lo = pitch + sgn * D(k - 1), hi = p;
        for (let i = 0; i < 16; i++) { const m = (lo + hi) / 2; if (ok(m)) hi = m; else lo = m; }
        tp = hi;
        break;
      }
    }
    const a = r - L4 * Math.cos(tp) - this.sh.x, b = z - L4 * Math.sin(tp) - this.sh.y;
    const c = Math.max(-1, Math.min(1, cosElbow(tp)));
    const q = -Math.acos(c);                                // elbow up
    const a1 = Math.atan2(b, a) - Math.atan2(L3 * Math.sin(q), L2 + L3 * Math.cos(q));
    return { yaw, a1, a2: a1 + q, a3: tp };
  }

  // Driver joint angles (as in the arm driver) -> absolute link angles.
  fromDriver({ base = 0, shoulder = 0, elbow = 0, wrist = 0 }) {
    const a1 = Math.PI / 2 - shoulder, a2 = a1 + elbow;
    return { yaw: base, a1, a2, a3: a2 + wrist };
  }

  // Apply a pose: s (rail position, m), j (link angles), grip (rad, + closes), roll (rad).
  pose({ s, j, grip = 0, roll = 0 }) {
    const n = this.n;
    n.carriage.position.y = (s - RAIL_MID) * 1000;
    n.yaw.rotation.z = j.yaw;
    const [r1, r2, r3] = this.rest;
    n.shoulder.rotation.y = -(j.a1 - r1);
    n.elbow.rotation.y = -((j.a2 - j.a1) - (r2 - r1));
    n.wrist.rotation.y = -((j.a3 - j.a2) - (r3 - r2));
    n.roll.rotation.x = roll;
    for (const [side, sg] of [['L', 1], ['R', -1]]) {
      const g = this.grip0[side], th = sg * grip;
      n['gear_' + side].rotation.z = th;
      n['idler_' + side].rotation.z = th;
      const v = g.finger.clone().sub(g.gear).applyAxisAngle(new THREE.Vector3(0, 0, 1), th);
      n['finger_' + side].position.copy(g.gear).add(v);
    }
  }

  // Googly eyes: each pupil is a damped mass in its eye, pulled down and thrown about by the
  // carriage and the base turning.
  wobble(dt) {
    if (dt <= 0) return;
    const y = this.n.carriage.position.y, yaw = this.n.yaw.rotation.z;
    const vy = this.lastS === null ? 0 : (y - this.lastS) / dt, ay = (vy - this.lastV) / dt;
    const w = (yaw - this.lastYaw) / dt, aw = (w - this.lastW) / dt;
    this.lastS = y; this.lastV = vy; this.lastYaw = yaw; this.lastW = w;
    const room = 7.8 - 4.6, c = Math.cos(yaw);
    for (const e of this.pupils) {
      const f = [-ay * c * 0.02 - aw * 25, -3.4];
      for (let i = 0; i < 2; i++) { e.v[i] += (f[i] - 2.5 * e.v[i]) * dt * 60; e.p[i] += e.v[i] * dt; }
      const r = Math.hypot(e.p[0], e.p[1]);
      if (r > room) {
        const u = [e.p[0] / r, e.p[1] / r], vn = e.v[0] * u[0] + e.v[1] * u[1];
        e.p = [u[0] * room, u[1] * room];
        if (vn > 0) { e.v[0] -= 1.4 * vn * u[0]; e.v[1] -= 1.4 * vn * u[1]; }
      }
      e.o.position.set(e.home.x, e.home.y + e.p[0], e.home.z + e.p[1]);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Props: the desk mat, the charger and the AirPods case, and the sonar's beam.

export function addProps(robot, { mat = true } = {}) {
  const parent = robot.n.robot, props = {};
  const std = (color, rough = 0.5, metal = 0) => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal });
  if (mat) {
    const shape = new THREE.Shape(), w = 1000, h = 470, r = 30;
    shape.moveTo(-w / 2 + r, -h / 2);
    shape.lineTo(w / 2 - r, -h / 2); shape.quadraticCurveTo(w / 2, -h / 2, w / 2, -h / 2 + r);
    shape.lineTo(w / 2, h / 2 - r); shape.quadraticCurveTo(w / 2, h / 2, w / 2 - r, h / 2);
    shape.lineTo(-w / 2 + r, h / 2); shape.quadraticCurveTo(-w / 2, h / 2, -w / 2, h / 2 - r);
    shape.lineTo(-w / 2, -h / 2 + r); shape.quadraticCurveTo(-w / 2, -h / 2, -w / 2 + r, -h / 2);
    const m = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth: 2, bevelEnabled: false }), std(0xb9a48c, 1));
    m.rotation.z = Math.PI / 2;                    // long side along the rail
    m.position.set(110, 0, -2.2);
    m.receiveShadow = true;
    parent.add(m);
  }
  // Charger: a dark disc 1.2 cm high, its rim lights up green when charging.
  const charger = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(46, 48, 12, 64), std(0x16161a, 0.35));
  body.rotation.x = Math.PI / 2; body.position.z = 6;
  const face = new THREE.Mesh(new THREE.CylinderGeometry(40, 40, 0.6, 64), std(0x0c0c0e, 0.25));
  face.rotation.x = Math.PI / 2; face.position.z = 12.2;
  // The light ring around the top face, green while charging.
  const ringMat = new THREE.MeshStandardMaterial({ color: 0x2a2a2e, emissive: 0x00d040, emissiveIntensity: 0, roughness: 0.4 });
  const ring = new THREE.Mesh(new THREE.TorusGeometry(42.5, 1.8, 10, 96), ringMat);
  ring.position.z = 12.2;
  charger.add(body, face, ring);
  charger.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  parent.add(charger);
  props.charger = charger;
  props.glow = (g) => {
    ringMat.emissiveIntensity = 0.9 * g;
    ringMat.color.setHex(g > 0.05 ? 0x1f9a45 : 0x2a2a2e);
  };
  // AirPods case, lying flat: 61 x 45 x 21 mm (fetch.yaml); its 45 mm side across the fingers.
  const kase = new THREE.Mesh(new RoundedBoxGeometry(61, 45, 21, 4, 8), std(0xf6f6f4, 0.25));
  kase.castShadow = true; kase.receiveShadow = true;
  parent.add(kase);
  props.kase = kase;
  // The sonar's beam, from the sensor along the rail to the far end.
  const beamMat = new THREE.MeshBasicMaterial({ color: 0x4060ff, transparent: true, opacity: 0, depthWrite: false });
  const beam = new THREE.Mesh(new THREE.ConeGeometry(18, 1, 32, 1, true), beamMat);
  parent.add(beam);
  props.beam = (s, a) => {
    const y0 = (s - RAIL_MID) * 1000 + 80, y1 = 395 - 3, len = Math.max(1, y1 - y0);
    beam.scale.set(1, len, 1);
    beam.rotation.z = Math.PI;                      // cone tip at the sensor, opening toward +y
    beam.position.set(-30, y0 + len / 2, 65);
    beamMat.opacity = 0.22 * a;
    beam.visible = a > 0.01;
  };
  return props;
}

// ---------------------------------------------------------------------------------------------
// Timelines. A timeline is a list of segments; each moves the robot from where the last left it
// to its targets over d seconds. Arm targets:
//   {home: true}                        the power-on pose (every task starts there)
//   {polar: [yaw, r, z, pitch]}         as the task code logs them: r, z in m (z from the arm's
//                                       zero), angles in radians
//   {desk: [x, y, z, pitch]}            a fingertip point on the desk (z up from the desk), held
//                                       there while the carriage moves: a planted push stroke
// Other fields: s (rail, m), grip, roll, glow, beam (0..1); kase: 'held' | [x, y, z, turn],
// applied at the start of the segment; kaseTo: [x, y, z, turn], the case pushed there over it.

// The firmware's power-on pose (arm.py HOME: servo units 408, 129, 177 around 500, 0.24 deg each),
// curled forward over the desk. Every task starts from it.
const HOME = { shoulder: D((408 - 500) * 0.24), elbow: D((129 - 500) * 0.24), wrist: D((177 - 500) * 0.24) };

const ease = (u) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(Math.max(u, 0), 1));
const lerp = (a, b, u) => a + (b - a) * u;

export class Player {
  constructor(robot, props, segments) {
    this.robot = robot; this.props = props;
    this.set(segments);
  }

  set(segments) {
    let st = { s: 0.47, arm: { home: true }, grip: 0.15, roll: 0, glow: 0, beam: 0, kase: null };
    this.segs = []; let t = 0;
    for (const sg of segments) {
      const from = { ...st };
      const to = { ...st };
      for (const k of ['s', 'arm', 'grip', 'roll', 'glow', 'beam']) if (sg[k] !== undefined) to[k] = sg[k];
      if (sg.kase !== undefined) from.kase = to.kase = sg.kase;
      if (sg.kaseTo !== undefined) to.kase = sg.kaseTo;        // pushed along over the segment
      this.segs.push({ t0: t, d: sg.d, from, to, linear: sg.linear });
      t += sg.d; st = to;
    }
    this.length = t;
  }

  // Arm target -> {yaw, r, z, pitch} in the arm's frame (mm), with the carriage at s.
  polarOf(arm, s) {
    const R = this.robot;
    if (arm.polar) {
      const [yaw, r, z, pitch] = arm.polar;
      return { yaw, r: r * 1000, z: (z + ARM_ZERO) * 1000 - R.plate, pitch };
    }
    const [x, y, z, pitch] = arm.desk, dx = x * 1000, dy = (y - s) * 1000;
    return { yaw: Math.atan2(dy, dx), r: Math.hypot(dx, dy), z: z * 1000 - R.plate, pitch };
  }

  jointsOf(arm, s) {
    return arm.home ? this.robot.fromDriver(HOME) : this.robot.ik(this.polarOf(arm, s));
  }

  at(t) {
    t = Math.min(Math.max(t, 0), this.length);
    let sg = this.segs[this.segs.length - 1];
    for (const x of this.segs) if (t < x.t0 + x.d) { sg = x; break; }
    const u = sg.d > 0 ? (sg.linear ? Math.min(1, (t - sg.t0) / sg.d) : ease((t - sg.t0) / sg.d)) : 1;
    const A = sg.from, B = sg.to, s = lerp(A.s, B.s, u);
    let j;
    if (A.arm.desk && B.arm.desk) {                  // straight line on the desk
      const p = A.arm.desk.map((v, i) => lerp(v, B.arm.desk[i], u));
      j = this.robot.ik(this.polarOf({ desk: p }, s));
    } else if (!A.arm.home && !B.arm.home) {             // sweep round the base
      const a = this.polarOf(A.arm, s), b = this.polarOf(B.arm, s);
      j = this.robot.ik({ yaw: lerp(a.yaw, b.yaw, u), r: lerp(a.r, b.r, u), z: lerp(a.z, b.z, u), pitch: lerp(a.pitch, b.pitch, u) });
    } else {                                         // joint space
      const a = this.jointsOf(A.arm, s), b = this.jointsOf(B.arm, s);
      j = Object.fromEntries(Object.keys(a).map((k) => [k, lerp(a[k], b[k], u)]));
    }
    return { s, j, grip: lerp(A.grip, B.grip, u), roll: lerp(A.roll, B.roll, u),
      glow: lerp(A.glow, B.glow, u), beam: lerp(A.beam, B.beam, u),
      kase: Array.isArray(A.kase) && Array.isArray(B.kase) ? A.kase.map((x, i) => lerp(x, B.kase[i], u)) : A.kase };
  }

  show(t) {
    const R = this.robot, P = this.props, st = this.at(t);
    R.pose(st);
    if (P) {
      P.glow(st.glow);
      P.beam(st.s, st.beam);
      const k = P.kase;
      if (st.kase === 'held') {
        R.root.updateMatrixWorld(true);
        const local = R.n.robot.worldToLocal(R.n.tip.getWorldPosition(new THREE.Vector3()));
        local.z += 10.5 - 4;                                     // fingertips a little below its middle
        k.position.copy(local);
        // Its 45 mm side along the line between the fingers (the tip frame's y).
        const q = R.n.robot.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(R.n.tip.getWorldQuaternion(new THREE.Quaternion()));
        const across = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
        k.rotation.set(0, 0, Math.atan2(across.y, across.x) - Math.PI / 2);
        k.visible = true;
      } else if (st.kase) {
        const [x, y, z, turn] = st.kase;
        k.position.copy(R.deskToModel(x, y, z + 0.0105));
        k.rotation.set(0, 0, turn);
        k.visible = true;
      }
    }
    return st;
  }
}

// A push stroke burst, as fetch.py's gait does it: the pad (closed gripper) planted on the desk in
// the channel beside the carriage, 14 cm along the rail from the base axis; the arm reaches out
// while the pad holds, so the carriage moves the other way. `moved` is the total travel.
export function strokes(s0, n, moved, { speed = 1 } = {}) {
  const segs = [], step = moved / n, side = -Math.sign(moved), near = 0.14;
  const lift = 0.03, d = (x) => x / speed;
  let s = s0;
  const padZ = (y) => (Math.abs(y - 0.441) < 0.04 ? 0.0135 : 0.0);   // on the crossbar
  const pitch = (dist) => D(-90 + 25 * Math.min(1, Math.max(0, (dist - 0.14) / 0.1)));
  segs.push({ d: d(0.8), arm: { polar: [side * D(90), near, 0.06, pitch(near)] }, grip: 0.15 });
  for (let i = 0; i < n; i++) {
    const ya = s + side * near, far = near + Math.abs(step);
    segs.push({ d: d(0.35), arm: { desk: [0, ya, padZ(ya), pitch(near)] } });
    s += step;
    segs.push({ d: d(1.1), s, arm: { desk: [0, ya, padZ(ya), pitch(far)] } });
    segs.push({ d: d(0.25), arm: { desk: [0, ya, padZ(ya) + lift, pitch(far)] } });
    const yb = s + side * near;
    segs.push({ d: d(0.5), arm: { desk: [0, yb, padZ(yb) + lift, pitch(near)] } });
  }
  return { segs, s };
}
