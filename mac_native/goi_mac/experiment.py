import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .config import write_json
from .geometry import rail_position
from .motion import plan_stroke


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_measurement(folder, name, measurement):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(folder / f"{name}.jpg"), measurement.frame):
        raise OSError("Failed to write measurement image")
    data = {"T_W_B": measurement.T_W_B.tolist(), "q": list(measurement.q), **measurement.metadata}
    write_json(folder / f"{name}.json", data)
    return data


class RunLog:
    FIELDS = ["trial", "mode", "started_utc", "command_mm", "s_before_mm", "s_after_mm",
              "displacement_mm", "elapsed_s", "status", "error"]

    def __init__(self, folder, config, mode):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.mode = mode
        write_json(self.folder / "config.json", config)
        self.file = (self.folder / "trials.csv").open("w", newline="", buffering=1)
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
        self.writer.writeheader()
        self.events = (self.folder / "events.jsonl").open("w", buffering=1)

    def event(self, **data):
        self.events.write(json.dumps({"time_s": time.time(), **data}, allow_nan=False)+"\n")

    def row(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()
        self.events.close()


def run_trials(arm, observer, observation, rail, cfg, commands, log):
    small_progress = 0
    for i, delta in enumerate(commands, 1):
        started = time.monotonic()
        row = {"trial": i, "mode": log.mode, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "command_mm": delta*1000, "status": "failed", "error": ""}
        try:
            before = observer.measure()
            save_measurement(log.folder, f"{i:03d}-before", before)
            s0 = rail_position(before.T_W_B, rail)
            row["s_before_mm"] = s0*1000
            margin = cfg["motion"]["travel_margin_m"]
            lo, hi = rail["s_min_m"]+margin, rail["s_max_m"]-margin
            if not (lo <= s0 <= hi and lo <= s0+delta <= hi):
                raise ValueError("Requested stroke too close to taught rail limits")
            direction_base = before.T_W_B[:3, :3].T @ np.asarray(rail["direction_W"])
            plan = plan_stroke(before.q, observation, delta, direction_base, cfg["motion"])
            write_json(log.folder / f"{i:03d}-plan.json", {
                "delta_m": delta, "initial_q": plan.initial,
                "segments": [{"name": s.name, "step_ms": s.step_ms, "points_rad": s.points} for s in plan.segments]})
            log.event(trial=i, phase="motion_start")
            arm.execute_plan(plan, cfg["motion"])
            log.event(trial=i, phase="motion_end")
            after = observer.measure()
            save_measurement(log.folder, f"{i:03d}-after", after)
            s1 = rail_position(after.T_W_B, rail)
            row.update(s_after_mm=s1*1000, displacement_mm=(s1-s0)*1000)
            if not rail["s_min_m"] <= s1 <= rail["s_max_m"]:
                raise ValueError("Measured base outside rail limits")
            if abs(s1-s0) > abs(delta)*1.8+.005 or (s1-s0)*np.sign(delta) < -.003:
                raise ValueError("Unexpected stroke magnitude/direction")
            small_progress = small_progress+1 if abs(s1-s0) < .003 else 0
            if small_progress >= 3:
                raise ValueError("Three strokes with <3 mm progress")
            row["status"] = "ok"
        except BaseException as e:
            arm.stop()
            row["error"] = str(e) or type(e).__name__
            row["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
            log.event(trial=i, phase="abort", error=row["error"])
            raise
        finally:
            row["elapsed_s"] = round(time.monotonic()-started, 3)
            log.row(row)
        print(f"Trial {i}: command {delta*1000:+.1f} mm; measured {row['displacement_mm']:+.1f} mm", flush=True)
