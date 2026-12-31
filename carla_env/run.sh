#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:-both}
case "$mode" in
    03 | 06) towns=("$mode") ;;
    both) towns=(03 06) ;;
    *)
        echo "Usage: bash run.sh [03|06|both]"; exit 2
        ;;
esac
out=${OUTPUT_DIR:-"$here/../results/$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(realpath "$out")
echo "Output: $out"
cd "$here"
: "${GPU_PYTHON:?Set GPU_PYTHON}" "${SAM_ROOT:?Set SAM_ROOT}" "${SAM_CHECKPOINT:?Set SAM_CHECKPOINT}" "${SIGMA_2D:?Set SIGMA_2D}"
twist="${BRIDGE_SRC:-$HOME/.cache/sigma/ros-bridge}/carla_twist_to_control/src/carla_twist_to_control/carla_twist_to_control.py"
test -s "$twist" || {
    echo "Run build.sh or set BRIDGE_SRC"; exit 1
}
python -c 'import cv2, PIL, numpy, scipy, clarabel, imageio_ffmpeg'
g++ -O3 -fPIC -shared planning/gap.cpp -o planning/gap.so
# Isolate each town so its exit trap only stops its own workers and containers.
drive() (
    set -e
    town=Town$1
    SECONDS=0
    dir=$out/$town
    mkdir -p "$dir"/{logs,tmp,online,state}
    chmod 777 "$dir/state"
    image=carlasim/carla:0.9.13
    io=tmp
    if [[ $1 == 06 ]]; then
        image=${MAP_IMAGE:-carlasim-local:0.9.13-maps}
        io=online
    fi
    docker run --rm --network none "$image" test -f "CarlaUE4/Content/Carla/Maps/$town.umap"
    server=
    ros=
    worker=
    cleanup() {
        touch "$dir/stop"
        for id in "$ros" "$server"; do
            if [[ -n $id ]]; then
                docker logs "$id" >"$dir/logs/$id.log" 2>&1 || true
                docker stop -t 2 "$id" >/dev/null || true
                docker rm "$id" >/dev/null || true
            fi
        done
        if [[ -n $worker ]]; then wait "$worker" || true; fi
    }
    trap cleanup EXIT
    echo "Starting $town"
    bash planning/host.sh "$dir" "$1" >"$dir/logs/host" 2>&1 &
    worker=$!
    server=$(docker run -d --network none --gpus all --shm-size 2g -e NVIDIA_DRIVER_CAPABILITIES=all \
        -v "$dir/state:/simulation" "$image" /bin/bash ./CarlaUE4.sh -RenderOffScreen -nosound \
        -quality-level=Epic -prefernvidia -ResX=640 -ResY=360 -UserDir=/simulation)
    sleep 18
    docker run --rm --network "container:$server" carla-ros-bridge:noetic python3 -c '
import carla,sys
c=carla.Client("127.0.0.1",2000)
c.set_timeout(55)
print(c.load_world(sys.argv[1]).get_map().name)' "$town"
    ros=$(docker run -d --network "container:$server" -e ROS_IP=127.0.0.1 -e ROS_MASTER_URI=http://127.0.0.1:11311 \
        -e ROS_HOME=/runtime/logs -e SCENARIO_TOWN="$town" -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$here:/demo:ro" -v "$dir:/runtime" -v "$twist:/twist.py:ro" sigma-rda:clean \
        bash -ec 'source install/setup.bash; exec roslaunch /demo/ros/scene.launch town:="$SCENARIO_TOWN"')
    # Start driving only after model warmup. Later requests run asynchronously.
    until [[ -e $dir/service/ready && -e $dir/planner_ready && -e $dir/$io/ready ]]; do
        kill -0 "$worker" || exit 1
        if ((SECONDS > ${SIGMA_WARMUP_SECONDS:-360})); then
            echo "Warmup timeout. See $dir/logs/{vision,cloud,host}"; exit 1
        fi
        sleep 1
    done
    docker exec -d "$ros" bash -c 'bash /demo/ros/drive.sh >/runtime/logs/control 2>&1'
    python -B ros/monitor.py "$dir"
)
for town in "${towns[@]}"; do drive "$town"; done
python -B video/film.py "$out" | tee "$out/render.log"
movie="$out/SIGMA-Decision.mp4"
"$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" -nostdin -v error -xerror -i "$movie" -map 0:v:0 -f null -
echo "Video: $movie"
