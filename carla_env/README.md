# CARLA environment for SIGMA

Run Town03 and Town06 from spawn to the route checkpoint. The same command records the cameras, logs inference and control events, renders the video and checks that it decodes.

The server uses the [CARLA 0.9.13 release](https://github.com/carla-simulator/carla/releases/tag/0.9.13). The bridge runs in a separate container. We use [CARLA ROS Bridge](https://github.com/carla-simulator/ros-bridge/tree/e9063d97ff5a724f76adbb1b852dc71da1dcfeec) and the project's ROS adaptation of [RDA, Han et al.](https://doi.org/10.1109/LRA.2023.3242138). The detector and SAM run on the host GPU. The host CPU evaluates 32 sampled plans while the ROS node continues controlling the ego vehicle.

For the [four-vehicle experiment](fleet/README.md), run `bash fleet/run.sh tables` here to compare seven allocation policies on the recorded drives. The table calculation requires only Python, NumPy and pandas.

## Where to start

If you have already cloned SIGMA, run `cd carla_env` from the repository root. Otherwise start here.

```bash
git clone https://github.com/cjychenjiayi/SIGMA.git
cd SIGMA/carla_env
```

All commands below run from this directory and reuse the [2D perception module](../perception2d/).

After setup, run `bash run.sh both` from this directory. Use `bash run.sh 03` or `bash run.sh 06` for one scene. The script starts the simulator, runs the local controller and inference workers, then renders the recording.

| Directory | What to read |
| --- | --- |
| [scenarios/](scenarios/) | Each town has its own spawn and obstacle definitions, waypoints, RDA parameters, detector matching and control loop. |
| [perception/](perception/) | `models.py` loads the detectors and SAM. `cloud.py` keeps the models warm between requests. |
| [planning/](planning/) | `host.sh` starts the workers. `host.py` selects the town. `intersection.py` and `highway.py` evaluate planning gain. `traffic_tree.py` and `policy.py` check the response and choose an action. |
| [ros/](ros/) | `scene.launch` starts the bridge and ego vehicle. `drive.sh` starts traffic, recording and RDA. `monitor.py` checks the route endpoint and summarizes the run. |
| [docker/](docker/) | Bridge and controller image definitions, the bridge build script and ROS message definitions. |
| [video/](video/) | `film.py` renders both drives from the recorded camera frames, poses and decisions. |

### Follow a switch

Local RDA control continues while the host estimates gain. The planner compares the local path with 32 sampled alternatives. Each town checks the response again when it arrives.

- **Town03** — [vision.py](scenarios/Town03/vision.py) matches the doghouse and truck. [intersection.py](planning/intersection.py) evaluates the turn. [core.py](scenarios/Town03/core.py) accepts a fresh turn response while the vehicle is still approaching the junction.
- **Town06** — [vision.py](scenarios/Town06/vision.py) matches the obstacle group. [highway.py](planning/highway.py) scores the bypasses. [bridge.py](scenarios/Town06/bridge.py) checks the request ID, geometry and remaining time before updating the reference.

To change controller parameters, edit the corresponding town's `config.yaml`. The RDA sample time sets the prediction step. The ROS control loop is configured for 20 Hz in Town06 and 10 Hz in Town03 and Town04. CARLA advances by 0.1 s per simulation tick.

After setup, choose the experiment below. Run these commands inside `carla_env` with the CPU environment active.

| Experiment | Command | Output |
| --- | --- | --- |
| Static · Town06 | `bash run.sh 06` | Online drive past two obstacle groups |
| Dynamic · Town03 | `bash run.sh 03` | Online turn with a moving Cybertruck |
| Four vehicles · archived | `bash fleet/run.sh all` | Recomputed gains, tables and videos from stored observations and tracks |
| Four vehicles · live | `FLEET_OUT="$HOME/sigma-fleet-live" bash fleet/run.sh live` | New ROS + RDA drives and tables with fixed scheduling inputs |

For either fleet command, install `python -m pip install -r fleet/requirements.txt` in the CPU environment. See [fleet setup and recovery](fleet/README.md#collect-new-drives) before a live run.

## 1. Build the bridge and RDA images

Start in the extracted directory on Linux x86-64 with Docker, NVIDIA Container Toolkit, Git, g++, curl, unzip and DejaVu Sans. Check GPU access before launching the simulator.

```bash
docker run --rm --gpus all ros:noetic-ros-base nvidia-smi
bash build.sh
```

The build reuses a compatible local `carla-ros-bridge:noetic` image. Otherwise it builds the headless packages from upstream revision e9063d9 on ros:noetic-ros-base. The upstream checkout also supplies the unmodified twist converter. Its default location is ~/.cache/sigma/ros-bridge. To use another checkout set BRIDGE_SRC to its absolute path before building and running. Set REBUILD_BRIDGE=1 to force a clean bridge build. The second image, sigma-rda:clean, adds the RDA numerical dependencies and compiles two ROS messages. The controller source is mounted read-only at runtime.

Town03 ships with the base image. If Town06 is missing, use the [Town06 map package](https://github.com/cjychenjiayi/SIGMA/releases/tag/town06-0.9.13) for CARLA 0.9.13. It includes the level and its supporting assets. Run the following block in place of the standalone `bash build.sh` above.

```bash
curl -fL -o Town06-CARLA-0.9.13.tar.gz https://github.com/cjychenjiayi/SIGMA/releases/download/town06-0.9.13/Town06-CARLA-0.9.13.tar.gz
echo '6277eff320cd0737358ceaaa470d6cec92021966117572f22ad559254fbd1f70  Town06-CARLA-0.9.13.tar.gz' | sha256sum -c - && bash build.sh Town06-CARLA-0.9.13.tar.gz
```

If Town06 is already installed under `/home/carla` in another CARLA 0.9.13 image, run `bash build.sh` and set `MAP_IMAGE` to that image before launching.

## 2. Install host dependencies

Run the following from the same directory. Use Python 3.9 with venv for the CUDA 11.3 detector environment. The planning and video environment was tested on Python 3.13. Install system ImageMagick libraries for Wand.

```bash
mkdir -p ../../sigma-deps
export DEPS="$(realpath ../../sigma-deps)"
git clone --depth 1 https://github.com/facebookresearch/segment-anything.git "$DEPS/sam"
curl -fL --retry 2 https://github.com/cjychenjiayi/SIGMA/releases/download/v1.0.0/SIGMA-weights.zip -o "$DEPS/weights.zip"
unzip -nq "$DEPS/weights.zip" -d ..
curl -fL --retry 2 https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -o "$DEPS/sam_vit_h.pth"
python3.9 -m venv "$DEPS/gpu"
"$DEPS/gpu/bin/python" -m pip install pip==23.0.1
"$DEPS/gpu/bin/python" -m pip install -r ../perception2d/benchmark/requirements-cu113.txt
python3 -m venv "$DEPS/cpu"
"$DEPS/cpu/bin/python" -m pip install numpy scipy clarabel pillow opencv-python-headless imageio-ffmpeg
```

## 3. Run

Set the following in each new shell. Existing installations can supply the same four absolute paths. Use the CPU environment as the active Python interpreter.

```bash
export DEPS="$(realpath ../../sigma-deps)"
source "$DEPS/cpu/bin/activate"
export GPU_PYTHON="$DEPS/gpu/bin/python"
export SIGMA_2D="$(realpath ../perception2d)"
export SAM_ROOT="$DEPS/sam"
export SAM_CHECKPOINT="$DEPS/sam_vit_h.pth"
bash run.sh both
```

Each run saves logs and video under a timestamped directory in `../results`. Set `OUTPUT_DIR` to choose a new absolute path. The script prints the path to `SIGMA-Decision.mp4`, which shows Town06 followed by Town03. Control runs alongside inference. The video follows the simulation clock (0.1 s per tick) and uses service timestamps for inference progress.

## 4. Check the run

The controller measures the age of an update from the camera timestamp to application in CARLA simulation time. In Town03, read `age` for events with `active=true` in `tmp/actions.jsonl`. In Town06, read `age` and `lead` for `apply` events in `online/controller.jsonl`. The age limit is 2.5 s. Town06 also checks for at least 3.5 s of remaining approach time. The [fleet timing notes](fleet/#timing-of-the-first-town06-request) describe the separate upload and computation benchmark.

- Town03 uses a mapped turn with a doghouse and a moving Cybertruck. Check tmp/actions.jsonl for active updates. The finish check requires a near stop past x = −67 m near the outgoing lane.
- Town06 uses two obstacle groups. Check online/controller.jsonl for apply events. The route checkpoint is x = 220 m. A late response can be rejected even when the estimated gain is positive.
- Check `summary.json` for the final position, accepted updates and collision messages. If the update list is empty, inspect `logs/control`, `logs/vision`, `logs/epg` and `logs/cloud`.
- planning/turn.npz holds the turn reference, recorded motion template and vehicle geometry. planning/errors.npy contains 2,568 KITTI residuals. Each row stores range, x/y and length/width errors in metres, and yaw error in radians. Each drive runs detection, segmentation, planning and control online. Cameras and obstacle geometry are associated using simulator projections.
- The two scenarios share a solver. Town03 retains the original location-dependent lower speed bound. Town06 keeps the current path index on a lane change and uses a 0.5 m/s lower bound.

The models have 360 seconds to load before driving starts. On slower disks, set `export SIGMA_WARMUP_SECONDS=600` before launch.

## RDA sources

The local controller adapts [RDA-planner](https://github.com/hanruihua/RDA-planner) and [rda_ros](https://github.com/hanruihua/rda_ros) by Han Ruihua. See the [solver license](ros/RDA_planner/LICENSE) and [upstream ROS license](ros/COPYING). The scenario adapters add CARLA obstacle messages, route updates and asynchronous service checks. The model weights and Town06 map assets are distributed separately.

## Generate the project videos

Complete the setup above and install `python -m pip install -r fleet/requirements.txt` in the active CPU environment. From `carla_env`, run one of these commands with a separate output directory for videos.

```bash
export FLEET_OUT="$HOME/sigma-videos"
bash videos.sh                        # Start Town06 and Town03, then render all videos.
# Or reuse a previous "bash run.sh both" recording, including decision-clock.json.
bash videos.sh /path/to/recording
```

[The script](videos.sh) uses [film.py](video/film.py) for the online demos and [showcase.py](fleet/showcase.py) to split them on their simulation timestamps. Town06.mp4 and Town03.mp4 show independent online runs at 1×. New runs may differ in response timing.

The four-vehicle videos use the [archived camera streams and tracks](fleet/README.md#video-inputs-and-timing). SIGMA-Overview.mp4 shows trial 02 at 2× between the observation panel and the ten-trial results. SIGMA.mp4 shows the full comparison at 1×. SIGMA-Fast-Slow.mp4 follows the first 20 seconds of the four aligned drives at 1×. All captions are in English.
