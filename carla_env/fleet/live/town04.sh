#!/bin/bash
# Run one EARN layout in an isolated CARLA and ROS network.
set -eo pipefail
cd "$(dirname "$0")"
dir=$1
mkdir -p "$dir"/{logs,tmp,state}
chmod 777 "$dir/state"
cp "assets/$2-02.json" "$dir/layout.json"
s=$(docker run -d --network none --gpus all --shm-size 2g -e NVIDIA_DRIVER_CAPABILITIES=all -v "$dir/state:/simulation" carlasim/carla:0.9.13 /bin/bash ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Epic -prefernvidia -ResX=640 -ResY=360 -UserDir=/simulation)
ros=
worker=
cleanup(){
 touch "$dir/stop"
 if [[ -n $worker ]]; then kill "$worker" 2>/dev/null || true; wait "$worker" || true; fi
 for id in "$ros" "$s"; do
    [[ -z $id ]] && continue
    docker logs "$id" > "$dir/logs/$id.log" 2>&1 || true
    docker stop -t 2 "$id" >/dev/null || true
    docker rm "$id" >/dev/null || true
 done
}
trap cleanup EXIT
if [[ $3 == assisted ]]; then
 PYTHONPATH="$PWD/env/perception:$PWD/env/planning:$SAM_ROOT" "$GPU_PYTHON" -Bu park_service.py "$dir" >"$dir/logs/cloud" 2>&1 &
 worker=$!
fi
sleep 18
docker run --rm --network "container:$s" -v "$PWD/env:/demo:ro" -v "$dir:/runtime" sigma-rda:clean python3 /demo/scenarios/Town04/spawn.py
twist="$BRIDGE_SRC/carla_twist_to_control/src/carla_twist_to_control/carla_twist_to_control.py"
ros=$(docker run -d --network "container:$s" -e ROS_IP=127.0.0.1 -e ROS_MASTER_URI=http://127.0.0.1:11311 -e ROS_HOME=/runtime/logs -e SCENARIO_TOWN=Town04 -e LAYOUT="$2" -e BRANCH="$3" -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD/env:/demo:ro" -v "$dir:/runtime" -v "$dir/spawn.json:/demo/scenarios/Town04/spawn.json:ro" -v "$twist:/twist.py:ro" sigma-rda:clean bash -ec 'source install/setup.bash; exec roslaunch /demo/ros/scene.launch town:=Town04')
if [[ -n $worker ]]; then
    until [[ -e $dir/ready ]]; do
        kill -0 "$worker" || exit 1
        if (( SECONDS > ${SIGMA_WARMUP_SECONDS:-360} )); then
            echo "Warmup timeout. See $dir/logs/cloud" >&2
            exit 1
        fi
        sleep 1
    done
fi
docker exec "$ros" bash /demo/scenarios/Town04/drive.sh >"$dir/logs/control" 2>&1
cat "$dir/summary.json"
