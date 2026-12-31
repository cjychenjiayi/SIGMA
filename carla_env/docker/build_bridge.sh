#!/usr/bin/env bash
# The image contains the headless bridge. The CARLA server runs separately.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:-ros-bridge}
revision=e9063d97ff5a724f76adbb1b852dc71da1dcfeec
if [[ ! -e "$dest" ]]; then
    git clone https://github.com/carla-simulator/ros-bridge.git "$dest"
    git -C "$dest" checkout --detach "$revision"
fi
if [[ $(git -C "$dest" rev-parse HEAD) != "$revision" ]] ||
    [[ -n $(git -C "$dest" status --porcelain --untracked-files=no) ]]; then
    echo "Choose a new directory or a clean checkout at $revision" >&2
    exit 1
fi
git -C "$dest" submodule update --init --recursive
image=carla-ros-bridge:noetic
if [[ ${REBUILD_BRIDGE:-0} == 1 ]] || ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build --no-cache -t "$image" -f "$here/Bridge.Dockerfile" "$dest"
fi
docker run --rm --network none "$image" bash -ec 'rospack find carla_ros_bridge; python3 -c "import carla, rospy, carla_msgs.msg, carla_ros_bridge.bridge"'
