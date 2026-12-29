#!/usr/bin/env bash
set -euo pipefail

task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$task_dir" || exit 1
task_python="${UNSNIFFER_PYTHON:-python}"
task_config_name=UnSniffer_bs16_4gpu
task_num_gpus="${UNSNIFFER_NUM_GPUS:-4}"
task_output="$task_dir/data/VOC-Detection/faster-rcnn/$task_config_name/random_seed_0"
mkdir -p "$task_output"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
task_args=(--dataset-dir ../VOC --num-gpus "$task_num_gpus"
  --config-file "VOC-Detection/faster-rcnn/$task_config_name.yaml" --random-seed 0)
if [[ -f "$task_output/last_checkpoint" ]]; then
  task_args+=(--resume)
fi
exec "$task_python" -u train_net.py "${task_args[@]}"
