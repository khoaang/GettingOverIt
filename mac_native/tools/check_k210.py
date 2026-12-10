"""Capture three photos through the existing K210 protocol, without opening the arm.

Uses the repository's WristCam implementation. It temporarily configures the K210
camera session in RAM (including USB serial baud), without flashing firmware or
writing camera files. Opening the camera can reset it. Use its identified port.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "arm_driver"))
sys.path.insert(0, str(ROOT / "src" / "goi_perception"))
from goi_perception.wrist_cam import WristCam


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", required=True)
    ap.add_argument("--arm-port", required=True, help="Excluded port, never opened")
    ap.add_argument("--out", required=True, help="New output folder")
    args = ap.parse_args()
    if args.port == args.arm_port:
        ap.error("Camera port must differ from the arm port")
    devices = {p.device for p in list_ports.comports()}
    if args.port not in devices:
        ap.error("Camera port is not enumerated")
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "camera_port": args.port,
              "excluded_arm_port": args.arm_port, "arm_opened": False, "photos": []}
    # Keep an instance even if __init__ fails, so its serial handle can be closed.
    camera = WristCam.__new__(WristCam)
    try:
        print("Opening K210 only; loading the existing temporary photo helper. No firmware flash.", flush=True)
        camera.__init__(args.port, live=False)
        for i in range(3):
            started = time.monotonic()
            img = camera.photo()
            path = folder / f"camera-{i+1}.jpg"
            if not cv2.imwrite(str(path), img):
                raise OSError("Image save failed")
            report["photos"].append({"path": str(path.resolve()), "shape": list(img.shape),
                                      "elapsed_s": round(time.monotonic()-started, 3)})
            print(path, flush=True)
        report["status"] = "captured"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        if hasattr(camera, "ser"):
            camera.close()
        (folder / "camera-check.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "captured" else 1


if __name__ == "__main__":
    raise SystemExit(main())
