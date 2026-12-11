#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$project_dir"
python_bin="${G1_PYTHON:-$project_dir/.venv/bin/python}"
: "${ISAAC_SIM_PATH:?Set ISAAC_SIM_PATH to your Isaac Sim installation}"
export G1_SCENE=living G1_HAND=dex3 G1_WBC=sonic G1_PHYSICS=isaac
export G1_SENSOR=mujoco G1_SONIC_DEVICE="${G1_SONIC_DEVICE:-cuda}"
export G1_DASHBOARD_PORT="${G1_DASHBOARD_PORT:-18722}"
export G1_ISAAC_SOCKET="${G1_ISAAC_SOCKET:-${XDG_RUNTIME_DIR:-/tmp}/humanoid-reality-view-$(id -u).sock}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ -e "$G1_ISAAC_SOCKET" ]]; then
  echo "Socket already exists: $G1_ISAAC_SOCKET. Stop its server or select another socket." >&2
  exit 1
fi
"$python_bin" -c 'import onnxruntime as o, os; assert os.environ["G1_SONIC_DEVICE"] != "cuda" or "CUDAExecutionProvider" in o.get_available_providers(), "CUDA ONNX Runtime is required"'
for asset in living_object_details.npz living_floor_texture.npz; do
  [[ -f "work/g1-rv/$asset" ]] || { echo "Missing map: run scripts/build_map.sh" >&2; exit 1; }
done
make -s -C work/g1-rv
"$python_bin" work/g1-isaac/build_scene.py --dex3 --living
bash work/g1-isaac/start.sh &
physics_pid=$!
cleanup() { kill "$physics_pid" 2>/dev/null || true; wait "$physics_pid" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
ready=0
for ((attempt=0; attempt<120; attempt++)); do
  kill -0 "$physics_pid" 2>/dev/null || { echo 'Physics server exited' >&2; exit 1; }
  if [[ -S "$G1_ISAAC_SOCKET" ]]; then ready=1; break; fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo 'Physics startup timed out' >&2; exit 1; }
"$python_bin" work/g1-vla/dashboard.py
