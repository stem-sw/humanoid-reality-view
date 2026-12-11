#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$project_dir"
python_bin="${G1_PYTHON:-$project_dir/.venv/bin/python}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1
mkdir -p work/g1-rv/object_surveys outputs/g1_reality_view
"$python_bin" work/g1-rv/capture_living_stereo.py work/g1-rv/living_stereo_rgb_pairs.npz
"$python_bin" work/g1-rv/map_living_stereo.py work/g1-rv/living_stereo_rgb_pairs.npz work/g1-rv/gaussians_living_rgb.npy
"$python_bin" work/g1-rv/build_floor_texture.py
for object in table toys sofa; do
  "$python_bin" work/g1-rv/capture_living_stereo.py "work/g1-rv/object_surveys/$object.npz" --object "$object"
done
"$python_bin" work/g1-rv/build_object_details.py
make -C work/g1-rv
