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
# A live run owns its output directory. Avoid mixing it with the archived tables.
if [[ $mode == live || $mode == resume || $mode == prepare ]]; then
    if [[ -e $FLEET_OUT/drives.csv && ! -d $FLEET_OUT/runs ]]; then
        echo "Set FLEET_OUT to a new directory for live recording." >&2
        exit 1
    fi
    exec 9>"$FLEET_OUT/.live.lock"
    flock -n 9 || { echo "Another run is using $FLEET_OUT." >&2; exit 1; }
    out="$FLEET_OUT/runs"
    work="$out/src"
    # Do not silently reuse a staged controller after editing the source or layouts.
    fingerprint=$(find ../planning ../ros ../perception ../scenarios ../run.sh live data/*.json data/forecast.npz forecast.py junction.py data/junction/* measure.py tables.py run.sh -type f \
        ! -name '*.pyc' ! -name '*.so' -print0 | sort -z | xargs -0 sha256sum | sha256sum)
    if [[ -e $work ]] && { [[ $(cat "$work/source.sha256" 2>/dev/null || true) != "$fingerprint" ]] ||
        ! (cd "$work" && sha256sum --quiet -c runtime.sha256); }; then
        echo "Staged source differs. Choose a fresh FLEET_OUT to avoid mixing runs." >&2
        exit 1
    fi
elif [[ -d $FLEET_OUT/runs ]]; then
    echo "Unset FLEET_OUT or choose a different directory for archived results." >&2
    exit 1
fi
case "$mode" in
    video) python tables.py video; exec python video.py ;;
    tables) exec python tables.py tables ;;
    junction|forecast|all|live|resume)
        plan="$FLEET_OUT/solver/env/planning"
        mkdir -p "$plan" "$FLEET_OUT/solver/assets"
        cp ../planning/{geometry.py,turn.py,straight.py,qp.py,turn.npz,errors.npy,gap.cpp} live/planter.py "$plan/"
        cp data/forecast.npz "$FLEET_OUT/solver/assets/"
        g++ -O3 -shared -fPIC "$plan/gap.cpp" -o "$plan/gap.so"
        PYTHONPATH="$plan" python junction.py "$FLEET_OUT"
        if [[ $mode == junction ]]; then exit 0; fi
        PYTHONPATH="$plan" python forecast.py
        if [[ $mode != live && $mode != resume ]]; then
            python tables.py "$mode"
            if [[ $mode == all ]]; then python video.py; fi
            exit 0
        fi ;;
    prepare) ;;
    *) echo "Usage: bash run.sh [tables|video|junction|forecast|all|prepare|live|resume]" >&2; exit 2 ;;
esac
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
    echo "$fingerprint" > "$tmp/source.sha256"
    (cd "$tmp" && find env assets *.sh *.py -type f ! -name '*.pyc' ! -name '*.so' -print0 | sort -z | xargs -0 sha256sum > runtime.sha256)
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
            state=$(python live/branch.py "$dest" "Town$town" "$phase" "$mode")
            if [[ $state == new ]]; then
                FLEET_PHASE=$phase OUTPUT_DIR="$dest" bash "$work/env/run.sh" "$town"
                python live/branch.py "$dest" "Town$town" "$phase" check
            fi
        done
    done
    for entry in 'park 1 local' 'junction 2 local' 'assisted 1 assisted'; do
        read -r folder layout branch <<< "$entry"
        request=probe
        if [[ $branch == assisted ]]; then request=service; fi
        state=$(python live/branch.py "$p/$folder" "" "$request" "$mode")
        if [[ $state == new ]]; then
            bash "$work/town04.sh" "$p/$folder" "$layout" "$branch"
            python live/branch.py "$p/$folder" "" "$request" check
        fi
    done
    ln -sfn probe/Town03 "$p/Town03"
    ln -sfn 06-probe/Town06 "$p/Town06"
done
python -c 'import measure; measure.pack()'
python tables.py live
