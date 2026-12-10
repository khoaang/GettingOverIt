"""Command line entry point. Hardware opens only in explicit live subcommands."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
import glob
import json
from pathlib import Path
import signal
import sys

import cv2
import numpy as np

from .calibration import intrinsics_from_images, teach_rail
from .config import handeye_for, load_config, read_json, required_file, write_json
from .experiment import RunLog, fingerprint, run_trials, save_measurement
from .geometry import end_pose, fit_handeye
from .hardware import ArmSerial
from .camera import open_camera as Camera
from .motion import joint_segment, plan_stroke
from .upstream import kin
from .vision import Measurement, Observer, TagEstimator, synchronized_sample


def observation_q(config):
    data = required_file(config, "observation_file")
    q = np.asarray(data["q"], float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Observation file must contain six finite measured q angles")
    return q.tolist()


def calibration_bundle(c):
    return {"intrinsics": required_file(c, "intrinsics_file"), "handeye": handeye_for(c),
            "tag": c["tag"], "directions": c["serial"]["directions"],
            "links_m": [kin.LINK_1, kin.LINK_2, kin.LINK_3, kin.LINK_4]}


@contextmanager
def live(c, with_observer=False):
    # Validate files before opening hardware: an ESP32 port open may cause homing.
    if not c["serial"]["port"]:
        raise ValueError("Select an explicit serial port using the devices command")
    if c["camera_mount"] not in ("after_roll", "before_roll"):
        raise ValueError("Set camera_mount; finger-mounted cameras are unsupported")
    estimator = TagEstimator(required_file(c, "intrinsics_file"), c["tag"])
    handeye = handeye_for(c) if with_observer else None
    camera, arm = None, None
    previous = signal.getsignal(signal.SIGTERM)
    def terminate(*_):
        raise KeyboardInterrupt("SIGTERM")
    signal.signal(signal.SIGTERM, terminate)
    try:
        camera = Camera(c["camera"], arm_port=c["serial"]["port"])
        print("Opening serial: ESP32 may reset and home. Keep its workspace clear.", flush=True)
        arm = ArmSerial(c["serial"])
        observer = Observer(arm, camera, estimator, handeye, c["measurement"]) if with_observer else None
        yield arm, camera, estimator, observer
    finally:
        if arm is not None:
            arm.close()
        if camera is not None:
            camera.close()
        signal.signal(signal.SIGTERM, previous)


def preview(args, c):
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    camera = Camera(c["camera"], arm_port=c["serial"].get("port"))
    try:
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c["tag"]["dictionary"]))
        detector = cv2.aruco.ArucoDetector(dictionary)
        print("Camera only. S saves a raw photo; Q quits. The arm port stays closed.")
        while True:
            _, seq, img = camera.frame()
            view = img.copy()
            corners, ids, _ = detector.detectMarkers(view)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(view, corners, ids)
            cv2.imshow("GOI camera - S save / Q quit", view)
            key = cv2.waitKey(1) & 255
            if key == ord("q"):
                break
            if key == ord("s"):
                path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{seq}.png"
                if not cv2.imwrite(str(path), img):
                    raise OSError("Image save failed")
                print(path)
    finally:
        camera.close()
        cv2.destroyAllWindows()


def capture(args, c):
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    data = {"intrinsics": required_file(c, "intrinsics_file"), "tag": c["tag"],
            "mount": c["camera_mount"], "roll_sign": c["roll_sign"],
            "directions": c["serial"]["directions"],
            "links_m": [kin.LINK_1, kin.LINK_2, kin.LINK_3, kin.LINK_4], "samples": []}
    write_json(folder / "samples.json", data)
    print("Commands: joints | pose b s e wp wr g (degrees) | sample | observe | locate NAME | quit")
    print("For hand-eye samples, both carriage and reference tag MUST remain fixed.")
    print("pose commands are dry-run unless capture was started with --execute.")
    with live(c) as (arm, camera, estimator, _):
        while True:
            try:
                parts = input("goi> ").strip().split()
            except EOFError:
                break
            if not parts:
                continue
            cmd = parts[0]
            if cmd in ("quit", "q"):
                break
            if cmd == "joints":
                print(np.rad2deg(arm.joints()).round(2).tolist())
            elif cmd == "pose":
                if len(parts) != 7:
                    print("Use: pose base shoulder elbow wrist_pitch wrist_roll gripper (degrees)")
                    continue
                target = np.deg2rad([float(v) for v in parts[1:]])
                segment = joint_segment("manual_pose", arm.joints(), target, 1500, c["motion"])
                print("Validated joint path to:", np.rad2deg(target).round(2).tolist())
                if args.execute:
                    arm.execute_segment(segment, c["motion"])
            elif cmd == "sample":
                arm.wait(c["measurement"]["settle_s"])
                sample, img = synchronized_sample(arm, camera, estimator, c["measurement"])
                path = folder / f"handeye-{len(data['samples']):03d}.jpg"
                if not cv2.imwrite(str(path), img):
                    raise OSError("Cannot save sample image")
                sample["image"] = path.name
                data["samples"].append(sample)
                write_json(folder / "samples.json", data)
                print(f"Saved sample {len(data['samples'])}; reprojection {sample['reprojection_px']:.3f} px")
            elif cmd == "observe":
                write_json(folder / "observation.json", {"q": arm.joints()})
                print("Saved observation.json; set observation_file to this path")
            elif cmd == "locate" and len(parts) == 2:
                if Path(parts[1]).name != parts[1] or parts[1] in (".", ".."):
                    raise ValueError("Use a simple filename for locate")
                h = handeye_for(c)
                obs = Observer(arm, camera, estimator, h, c["measurement"])
                m = obs.measure()
                m.metadata["calibration_id"] = fingerprint(calibration_bundle(c))
                save_measurement(folder, parts[1], m)
                print("Saved", parts[1], "base position in fixed-tag frame:", m.T_W_B[:3, 3].round(4).tolist())
            else:
                print("Unknown command")


def live_run(args, c):
    commands = [float(v)/1000 for v in args.strokes_mm.split(",")]
    if not commands or len(commands) > 200:
        raise ValueError("Provide 1..200 signed stroke lengths")
    if any(not np.isfinite(v) or not 0 < abs(v) <= c["motion"]["max_stroke_m"] for v in commands):
        raise ValueError("Every stroke must be finite, nonzero and within max_stroke_m")
    obsq = observation_q(c)
    bundle = calibration_bundle(c)
    rail = required_file(c, "rail_file")
    if rail["calibration_id"] != fingerprint(bundle):
        raise ValueError("Rail was taught with different calibration; teach again")
    # Offline preflight at the taught base orientation, including all intermediate poses.
    direction = np.asarray(rail["R_W_B"]).T @ np.asarray(rail["direction_W"])
    for delta in commands:
        plan_stroke(obsq, obsq, delta, direction, c["motion"])
    if not args.execute:
        print(f"Dry-run: {len(commands)} stroke plans validated. No camera/serial opened.")
        print("Live position, visibility and rail margins are checked again with --execute.")
        return
    if not c["serial"]["firmware_extensions_confirmed"]:
        raise ValueError("Custom firmware confirmation missing; refusing to open serial")
    log = RunLog(args.out, c, "hardware")
    write_json(log.folder / "calibration.json", bundle)
    write_json(log.folder / "rail.json", rail)
    write_json(log.folder / "observation.json", {"q": obsq})
    try:
        with live(c, True) as (arm, _, _, observer):
            log.event(phase="prepare_observation")
            # The firmware can home on serial open. Start by moving to the user's
            # taught observation pose through a checked joint trajectory.
            arm.execute_segment(joint_segment("prepare_observation", arm.joints(), obsq, 1500, c["motion"]), c["motion"])
            run_trials(arm, observer, obsq, rail, c, commands, log)
    except BaseException as e:
        log.event(phase="session_failed", error=str(e) or type(e).__name__)
        raise
    finally:
        log.close()


def example_pose():
    # A feasible illustrative pose, not a hardware-calibrated observation pose.
    j = kin.ik_exact(.14, 0, .18, np.deg2rad(-35))
    return [j[n] for n in kin.IK_JOINTS]+[0, -.03]


def demo(args, c):
    """Exercise the real experiment/logging loop with explicitly synthetic motion."""
    q = example_pose()
    class FakeArm:
        def __init__(self):
            self.q, self.s, self.stopped = q.copy(), .20, False
        def execute_plan(self, plan, _):
            if self.stopped:
                raise RuntimeError("Stopped")
            self.s += .8*plan.delta_m  # Synthetic gain, NOT a measured result.
            self.q = plan.segments[-1].points[-1].copy()
        def stop(self):
            self.stopped = True
    class FakeObserver:
        def measure(self):
            T = np.eye(4)
            T[1, 3] = arm.s
            img = np.full((320, 640, 3), 245, np.uint8)
            cv2.putText(img, "SIMULATION - NO HARDWARE", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 180), 2)
            cv2.putText(img, f"s = {arm.s*1000:.1f} mm", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 20), 2)
            return Measurement(T, arm.q.copy(), img, {"synthetic": True})
    arm = FakeArm()
    rail = {"origin_W_m": [0, 0, 0], "direction_W": [0, 1, 0], "R_W_B": np.eye(3).tolist(),
            "s_min_m": 0, "s_max_m": .5, "max_cross_track_m": .01, "max_rotation_deg": 5}
    log = RunLog(args.out, c, "simulation")
    try:
        run_trials(arm, FakeObserver(), q, rail, c, [.01, -.01, .02, -.02], log)
    finally:
        log.close()
    print("Simulation only; no camera or serial port was opened.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.local.json")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("devices", help="List serial ports without opening them")
    v = sub.add_parser("preview", help="Camera only; S saves raw calibration images")
    v.add_argument("--out", default="calibration/photos")
    v = sub.add_parser("tag", help="Generate the configured fixed-reference marker")
    v.add_argument("--out", default="calibration/tag.png")
    v = sub.add_parser("intrinsics", help="Calibrate using chessboard photos")
    v.add_argument("--images", required=True, help="Quoted glob")
    v.add_argument("--cols", type=int, required=True, help="Inner corners, not squares")
    v.add_argument("--rows", type=int, required=True)
    v.add_argument("--square-mm", type=float, required=True)
    v.add_argument("--out", default="calibration/intrinsics.json")
    v = sub.add_parser("capture", help="Interactive hand-eye capture / pose / observation / rail samples")
    v.add_argument("--out", required=True, help="New session folder")
    v.add_argument("--execute", action="store_true", help="Allow explicit pose commands to move joints")
    v = sub.add_parser("handeye", help="Fit T_E_C from a fixed-base, fixed-tag sample session")
    v.add_argument("--samples", required=True)
    v.add_argument("--out", default="calibration/handeye.json")
    v = sub.add_parser("teach-rail", help="Fit rail axis from two measured base locations")
    v.add_argument("--first", required=True)
    v.add_argument("--second", required=True)
    v.add_argument("--ruler-mm", type=float, help="Independent measured distance between locations")
    v.add_argument("--out", default="calibration/rail.json")
    v = sub.add_parser("plan", help="Hardware-free example stroke preflight")
    v.add_argument("--mm", type=float, default=10)
    v = sub.add_parser("run", help="Measured single strokes or a sequence; dry-run by default")
    v.add_argument("--strokes-mm", required=True, help="Comma-separated signed strokes, e.g. 10,-10,20,-20")
    v.add_argument("--execute", action="store_true")
    v.add_argument("--out", default=f"runs/{datetime.now():%Y%m%d-%H%M%S}")
    v = sub.add_parser("demo", help="Synthetic data/CSV demo, never opens hardware")
    v.add_argument("--out", default=f"runs/simulation-{datetime.now():%Y%m%d-%H%M%S}")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "devices":
            from serial.tools.list_ports import comports
            ports = list(comports())
            for port in ports:
                print(f"{port.device}\t{port.description}")
            if not ports:
                print("No serial ports found")
            return 0
        c = load_config(args.config)
        if args.command == "preview":
            preview(args, c)
        elif args.command == "tag":
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c["tag"]["dictionary"]))
            marker = cv2.aruco.generateImageMarker(dictionary, c["tag"]["id"], 800)
            marker = cv2.copyMakeBorder(marker, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(args.out, marker):
                raise OSError("Cannot save marker")
            print(f"Saved {args.out}; measure BLACK-square side after printing and set tag.size_m")
        elif args.command == "intrinsics":
            result = intrinsics_from_images(sorted(glob.glob(args.images)), args.cols, args.rows, args.square_mm/1000)
            write_json(args.out, result)
            print(f"Intrinsics saved; RMS {result['rms_px']:.3f} px")
        elif args.command == "capture":
            capture(args, c)
        elif args.command == "handeye":
            data = read_json(args.samples)
            T, report = fit_handeye(data["samples"], data["mount"], data["roll_sign"])
            if report["translation_max_m"] > .005 or report["rotation_max_deg"] > 3:
                raise ValueError(f"Hand-eye consistency failed: {report}; check fixed base, roll sign and geometry")
            result = {k: data[k] for k in ("mount", "roll_sign", "tag", "intrinsics", "directions", "links_m")}
            result.update(T_E_C=T.tolist(), report=report)
            write_json(args.out, result)
            print(json.dumps(report, indent=2))
        elif args.command == "teach-rail":
            result = teach_rail(read_json(args.first), read_json(args.second), c["motion"]["travel_margin_m"],
                                None if args.ruler_mm is None else args.ruler_mm/1000)
            write_json(args.out, result)
            print(f"Rail taught: {result['s_max_m']*1000:.1f} mm between measured endpoints")
        elif args.command == "plan":
            q = example_pose()
            plan = plan_stroke(q, q, args.mm/1000, [0, 1, 0], c["motion"])
            print(json.dumps({"mode": "offline_example", "delta_mm": args.mm,
                              "segments": [{"name": s.name, "waypoints": len(s.points)} for s in plan.segments]}, indent=2))
        elif args.command == "run":
            live_run(args, c)
        elif args.command == "demo":
            demo(args, c)
        return 0
    except KeyboardInterrupt:
        print("Stopped. No next action will be sent.", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
