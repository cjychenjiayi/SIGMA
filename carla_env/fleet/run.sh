#!/bin/bash
# No containers are started unless the user requests a live run.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export FLEET_OUT=$(realpath -m "${FLEET_OUT:-$here/outputs}")
cd "$here"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mode=${1:-all}
mkdir -p "$FLEET_OUT"
case "$mode" in
    video) python tables.py video; exec python video.py ;;
    tables) exec python tables.py tables ;;
    forecast|all|live)
        plan="$FLEET_OUT/solver/env/planning"
        mkdir -p "$plan" "$FLEET_OUT/solver/assets"
        cp ../planning/{geometry.py,turn.py,straight.py,qp.py,turn.npz,errors.npy,gap.cpp} live/planter.py "$plan/"
        cp data/forecast.npz "$FLEET_OUT/solver/assets/"
        g++ -O3 -shared -fPIC "$plan/gap.cpp" -o "$plan/gap.so"
        PYTHONPATH="$plan" python forecast.py
        if [[ $mode != live ]]; then
            python tables.py "$mode"
            if [[ $mode == all ]]; then python video.py; fi
            exit 0
        fi ;;
    prepare) ;;
    *) echo "Usage: bash run.sh [tables|video|forecast|all|prepare|live]" >&2; exit 2 ;;
esac
out="$FLEET_OUT/runs"
work="$out/src"
mkdir -p "$out"
if [[ ! -e $work ]]; then
    # Copy only the runtime dependencies. The single-car controller stays intact.
    tmp=$(mktemp -d "$out/stage.XXXXXX")
    mkdir -p "$tmp/env" "$tmp/assets"
    cp -r ../{planning,ros,perception,scenarios,run.sh} "$tmp/env/"
    patch --batch --no-backup-if-mismatch -p1 -d "$tmp/env" < live/fleet.patch
    cp -r live/Town04 "$tmp/env/scenarios/"
    cp live/{lookahead,planter}.py "$tmp/env/planning/"
    cp live/{approach,park_camera,park_service}.py live/town04.sh "$tmp/"
    cp data/{1-02.json,2-02.json,forecast.npz} "$tmp/assets/"
    mv "$tmp" "$work"
fi
if [[ $1 == prepare ]]; then exit 0; fi
: "${GPU_PYTHON:?}" "${SAM_ROOT:?}" "${SAM_CHECKPOINT:?}" "${SIGMA_2D:?}"
export BRIDGE_SRC=${BRIDGE_SRC:-$HOME/.cache/sigma/ros-bridge}
for i in $(seq -w 01 10); do
    p="$out/$i"
    mkdir -p "$p"
    for phase in probe service; do
        for town in 03 06; do
            dest="$p/$phase"
            if [[ $town == 06 ]]; then dest="$p/06-$phase"; fi
            if [[ ! -s $dest/Town$town/summary.json ]]; then
                FLEET_PHASE=$phase OUTPUT_DIR="$dest" bash "$work/env/run.sh" "$town"
            fi
        done
    done
    for entry in 'park 1 local' 'junction 2 local' 'assisted 1 assisted'; do
        read -r folder layout mode <<< "$entry"
        if [[ ! -s $p/$folder/summary.json ]]; then
            if [[ -e $p/$folder ]]; then echo "Inspect incomplete drive $p/$folder" >&2; exit 1; fi
            bash "$work/town04.sh" "$p/$folder" "$layout" "$mode"
        fi
    done
    ln -sfn probe/Town03 "$p/Town03"
    ln -sfn 06-probe/Town06 "$p/Town06"
done
python -c 'import measure; measure.pack()'
python tables.py live
