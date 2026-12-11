#!/usr/bin/env bash
set -euo pipefail
scene_dir="$(cd "$(dirname "$0")" && pwd)"
runtime_dir="${ISAAC_SIM_PATH:-$scene_dir/runtime}"
cd "$runtime_dir"
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec ./python.sh "$scene_dir/physx_server.py"
