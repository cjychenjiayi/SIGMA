#!/usr/bin/env bash
# Run after the CARLA and fleet setup. Pass an existing "run.sh both" directory
# to render the four English videos without starting either simulator again.
set -euo pipefail
if [[ $# -gt 0 ]]; then OUTPUT_DIR=$(realpath "$1"); fi
cd "$(dirname "$0")"
export FLEET_OUT="${FLEET_OUT:-$PWD/fleet/outputs}"
if [[ $# -eq 0 ]]; then
    export OUTPUT_DIR="${OUTPUT_DIR:-$PWD/../results/$(date +%Y%m%d-%H%M%S)}"
    bash run.sh both
fi
bash fleet/run.sh video
python fleet/showcase.py "$OUTPUT_DIR"
echo "Videos saved to $FLEET_OUT"
