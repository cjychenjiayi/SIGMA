#!/usr/bin/env bash
set -euo pipefail
archive=${1:-}
if [[ -n $archive ]]; then archive=$(realpath -e "$archive"); fi
cd "$(dirname "$0")"
src=${BRIDGE_SRC:-$HOME/.cache/sigma/ros-bridge}
mkdir -p "$(dirname "$src")"
docker image inspect carlasim/carla:0.9.13 >/dev/null 2>&1 || docker pull carlasim/carla:0.9.13
bash docker/build_bridge.sh "$src"
docker build -t sigma-rda:clean docker
if [[ -n $archive ]]; then
    # Keep the Docker build context limited to the map archive.
    context=$(mktemp -d)
    trap 'unlink "$context/assets.tar"; rmdir "$context"' EXIT
    ln "$archive" "$context/assets.tar" 2>/dev/null || cp "$archive" "$context/assets.tar"
    docker build -t carlasim-local:0.9.13-maps -f - "$context" <<'DOCKER'
FROM carlasim/carla:0.9.13
ADD --chown=carla:carla assets.tar /home/carla/
RUN test -s CarlaUE4/Content/Carla/Maps/Town06.umap
DOCKER
fi
