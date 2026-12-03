#!/usr/bin/env bash
# 3D playback of a simulated move_base (goi_model.viz) in Rerun. Host only, no ROS; uv fetches
# the Python deps into its cache, nothing is installed into the project.
#   host/viz.sh [--target 0.3] [--eta 0.6] [--save out.rrd]
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$repo/src/goi_model:$repo/src/arm_driver"
exec uv run --no-project --with rerun-sdk==0.22.1 --with numpy --with pyyaml \
    python -m goi_model.viz "$@"
