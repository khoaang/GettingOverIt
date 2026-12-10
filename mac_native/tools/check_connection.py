"""Standalone Mac connection diagnostic. Never sends motion or firmware commands.

Default: enumerate only. --probe --allow-reset opens one explicit arm port; USB
open may still reset/home the board. Do not point this at the K210 camera port.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import serial
from serial.tools import list_ports

from goi_mac.upstream import protocol


READ_COMMANDS = {protocol.CMD_VERSION_QUERY, protocol.CMD_SERVOS_READ,
                 protocol.CMD_DISTANCE_READ}


def request(port, command, timeout=2.0):
    if command not in READ_COMMANDS:
        raise ValueError("This diagnostic only permits version and telemetry requests")
    port.reset_input_buffer()
    packet = protocol.build_packet(command)
    if port.write(packet) != len(packet):
        raise OSError("Short serial write")
    parser = protocol.FrameParser()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for cmd, params in parser.feed(port.read(port.in_waiting or 1)):
            if cmd == command:
                return params
    raise TimeoutError(f"No response to read command {command}")


def probe(port_name, samples):
    result = {"port": port_name, "baudrate": 115200, "samples": [],
              "motion_commands_sent": False}
    port = serial.Serial(port=None, baudrate=115200, timeout=.05,
                         write_timeout=1, exclusive=True)
    port.dtr = False
    port.rts = False
    port.port = port_name
    phase = "open_and_configure"
    try:
        port.open()
        time.sleep(4)
        phase = "version_query"
        version = request(port, protocol.CMD_VERSION_QUERY)
        result["version_bytes"] = list(version)
        if len(version) < 2 or version[0] != 2:
            raise RuntimeError("Not identified as an arm controller with bus servos")
        # A version response does not establish trajectory/stop extension support.
        result["trajectory_extensions_verified"] = False
        phase = "telemetry"
        for _ in range(samples):
            row = {"utc": datetime.now(timezone.utc).isoformat()}
            try:
                positions = protocol.parse_servos_read(request(port, protocol.CMD_SERVOS_READ))
                row["raw_servo_positions"] = positions
                row["complete_joints"] = set(positions) == set(range(1, 7))
                row["degrees_default_directions"] = {
                    str(i): (p-protocol.POS_CENTER)*240/1000 for i, p in positions.items()}
            except (TimeoutError, ValueError) as exc:
                row["joint_error"] = str(exc)
            try:
                row["ultrasonic_distance_m"] = protocol.parse_distance(
                    request(port, protocol.CMD_DISTANCE_READ))
            except (TimeoutError, ValueError) as exc:
                row["distance_error"] = str(exc)
            result["samples"].append(row)
            if "joint_error" in row and "distance_error" in row:
                break
            time.sleep(.2)
        result["status"] = "telemetry_collected"
    except Exception as exc:
        result.update(status="failed", phase=phase, error=f"{type(exc).__name__}: {exc}")
    finally:
        if port.is_open:
            port.close()
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--allow-reset", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--out", help="New JSON file; existing files are never overwritten")
    args = ap.parse_args()
    if not 1 <= args.samples <= 10:
        ap.error("samples must be 1..10")
    if args.probe and (not args.allow_reset or not args.port):
        ap.error("--probe requires --port and --allow-reset (opening USB may home the arm)")
    if args.out and Path(args.out).exists():
        ap.error("Output already exists")
    devices = [{"port": p.device, "description": p.description, "vid": p.vid,
                "pid": p.pid, "location": p.location} for p in list_ports.comports()]
    report = {"utc": datetime.now(timezone.utc).isoformat(), "devices": devices,
              "mode": "probe" if args.probe else "enumeration_only"}
    if args.probe:
        if args.port not in {p["port"] for p in devices}:
            ap.error("Selected port is not currently enumerated")
        print("Opening the selected ARM port; USB reset/home may occur.", flush=True)
        report["arm"] = probe(args.port, args.samples)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        with Path(args.out).open("x") as handle:
            handle.write(text + "\n")
    return 1 if report.get("arm", {}).get("status") == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
