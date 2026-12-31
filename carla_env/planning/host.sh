#!/bin/bash
set -eu
dir=$(realpath "$1")
town=$2
cd "$(dirname "$0")/.."
export JOBS=$dir/service
gpu=${GPU_PYTHON:?Set GPU_PYTHON}
mkdir -p "$JOBS"
io="$dir/tmp"
if [[ $town == 06 ]]; then io="$dir/online"; fi
# Run SAM and the local detector in separate processes while ROS keeps driving.
PYTHONPATH="$SAM_ROOT" "$gpu" -Bu perception/cloud.py >"$dir/logs/cloud" 2>&1 &
cloud=$!
PYTHONPATH="$PWD/perception" "$gpu" -Bu "scenarios/Town$town/vision.py" "$io" >"$dir/logs/vision" 2>&1 &
edge=$!
trap 'touch "$JOBS/stop"; kill "$edge" 2>/dev/null || true; wait "$cloud" || true' EXIT
# Avoid nested BLAS threads inside the rollout worker pool.
export PYTHONPATH="$PWD/planning" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -Bu planning/host.py "$dir" "$town" >"$dir/logs/epg" 2>&1
