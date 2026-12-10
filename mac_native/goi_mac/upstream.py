"""Reuse the repository's pure FK/IK and wire protocol, without importing ROS.

Use an editable install from mac_native/ inside the original checkout. No copied
kinematics or second set of link lengths is maintained here.
"""
import importlib.util
import importlib
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2] / "src/arm_driver/arm_driver"


def load(name):
    path = SOURCE / f"{name}.py"
    if not path.is_file():
        raise RuntimeError(f"Missing upstream module {path}; use uv sync in the repository's mac_native folder")
    spec = importlib.util.spec_from_file_location(f"goi_mac._{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kin = load("kinematics")
protocol = load("protocol")


def wrist_camera_class():
    """Lazily import the existing USB/JPEG camera implementation; no device is opened."""
    root = SOURCE.parents[2]
    paths = [root / "src" / name for name in ("arm_driver", "goi_perception")]
    saved = sys.path[:]
    try:
        sys.path[:0] = [str(p) for p in paths]
        return importlib.import_module("goi_perception.wrist_cam").WristCam
    finally:
        sys.path[:] = saved
