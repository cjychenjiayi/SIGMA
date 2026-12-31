# Four vehicles sharing two cloud slots

[Watch the comparison](../../planning/media/SIGMA.mp4) · [View the observations](../../planning/media/SIGMA-Fleet-Light.png)

## Reproduce Tables VII and VIII

Use Linux, Python 3.13, g++, and the DejaVu Sans fonts. From the repository root, install the dependencies once in a virtual environment.

```bash
python -m pip install -r carla_env/fleet/requirements.txt
bash carla_env/fleet/run.sh all
```

This CPU command replans from the supplied detections, evaluates seven policies on the recorded trajectories and creates the English video and results figure. Outputs go to `carla_env/fleet/outputs/`. Set `FLEET_OUT` to choose a different directory. The renderer reads the individual trial 02 camera streams and draws the measured paths, timing and labels at 10 Hz. The figures in the opening chapter show the fixed inputs and predicted paths.

- `tables` uses the archived scores and tracks. Only NumPy and pandas are needed.
- `forecast` also solves the motion planning problems and writes the per-draw scores.
- `video` builds both videos and result figures using the archived scores.
- `all` recalculates the scores first and produces the same outputs.

## From observations to allocation

The four decision points are aligned for scheduling. Each vehicle has a fixed observation, pose and reference in the comparison. The planter is beside the parked cars in Town04-1. The sign in Town04-2 leaves the path unchanged.

1. **Estimate gain.** For each affected route, OCP weights possible margin removals by known-class confidence. SIGMA samples a joint geometric residual independently per matched box from the corresponding KITTI range bin. Each of 30 batches has 32 draws per route. A failed turn receives zero gain and remains in the denominator. The seeds change only the sampled geometry. See `forecast.py`, `data/forecast.npz` and `VIIa.csv`.
2. **Allocate slots.** Rank positive gains for OCP and SIGMA. At 3.5 s both serve Town03 first. OCP then serves Town04-1 and SIGMA serves Town06. EDF uses time to the nearest inflated obstacle. EARN checks the local path once over 4.5 s at 0.3 s intervals, with a 3 m proximity and 5 m progress requirement. ODCT + FIFO averages 24 arrival orders and OCP + FIFO averages six after gain screening. Local only uses RDA throughout. See `orders.csv` for every allocation.
3. **Score the allocation.** The window sets the cost interval after the decision point. For each selected route, evaluate 100 × (1 − corrected cost / local cost) with ground-truth boxes and the same KITTI-based local reference. Unserved routes score zero. Average over Town03, Town06 and Town04-1. The one-slot average weights 5, 10 and 15 s equally. See `VIIb.csv`. For the separate calibration check, `calibration.csv` compares both estimators with matching margins on 12 route–window pairs.

## Full-route measurements

A schedule selects between paired local and assisted CARLA runs. These were recorded separately using ROS and RDA. Each of ten trials contains both branches for the three affected routes and one shared drive for Town04-2. All policies use the same 70 recordings. The 30 forecast batches do not add driving trials.

`data/tracks.npz` keys are trial_scene_assisted (0 local, 1 assisted). Columns are seconds, x, y, reference error in metres and cloud update count. See `measure.track` for the start clocks and finish lines. `drives.csv` retains one row per drive.

- Time is elapsed simulation time to the finish line. Length sums consecutive planar displacements.
- ADE is the mean Euclidean distance at shared timestamps rounded to 0.01 s. Gap averages nearest-segment distance weighted by distance traveled. Each compares with the other nine assisted drives on the same route. Both are in centimetres.
- MeanCTE and MaxCTE are the time-sample mean and maximum distance to the fixed reference polyline in metres.
- `VIII.csv` averages over the three affected routes and ten trials. `four.csv` sums length and time across **all four** routes in each trial, then averages the ten totals. Total time is the sum of vehicle travel times, not wall-clock duration.

## Collect new drives separately

Follow the [single-vehicle setup](../README.md) first, including Docker, the ROS bridge, RDA, the GPU environment and checkpoints. Activate the CPU environment, install the fleet requirements above and check that `patch` and `flock` are on your PATH. Run from the repository root with a new output directory. The live mode keeps the allocation inputs fixed while collecting new local and assisted branches. Simulation timing can vary.

```bash
export FLEET_OUT="$HOME/sigma-fleet-live"
bash carla_env/fleet/run.sh prepare
bash carla_env/fleet/run.sh live
```

Preparation stages the fleet changes in the output directory. Live mode starts the simulators sequentially, records 70 drives and writes tables for those drives. The first step is optional. It applies the fleet patch to a private copy, leaving both single-vehicle scenarios unchanged.

**Restart.** With the same environment and `FLEET_OUT`, run `live` again to skip completed drives. A collision, missed endpoint, missing log or unexpected service state stops collection. Inspect the logs, then use `bash carla_env/fleet/run.sh resume` to move the affected branch to `$FLEET_OUT/attempts/<trial>/` and retry it. Retain these attempts when reporting failures. Travel metrics describe completed, collision-free drives. A source or configuration mismatch requires a fresh output directory. Unset `FLEET_OUT` before running the archived comparison.

### Controller settings

All policies use the same recorded branch for a given trial, route and service decision. These are controller targets in m/s. The trajectory metrics use measured odometry. All four controllers use a 0.25 s prediction step.

| Route | Horizon (steps) | ws / wu | Reference speed |
| --- | ---: | --- | --- |
| Town03 | 10 | 0.05 / 0.2 | 3.0 |
| Town06 | 18 | 0.2 / 0.2 | Initially 4.2, then service-dependent |
| Town04-1 | 18 | 0.2 / 1.4 | 4.5 |
| Town04-2 | 18 | 0.2 / 0.2 | 4.5 |

In [Town06](live/fleet.patch), accepting the first update sets the target to 4.7. Without it, the controller sets 3.5 when 155 < x < 190 m and retains that target until another change. Travel time therefore includes the speed response as well as the detour. Check `logs/control` for the transitions. [Town04-1](live/Town04/drive.sh) overrides the YAML value of wu at launch.

## Video inputs and timing

Run `bash carla_env/fleet/run.sh video` from the repository root. No CARLA or external editing software is needed.

- **SIGMA.mp4** compares OCP and SIGMA. The two policies share two drives and differ on two routes, giving six recorded camera streams. The renderer reads those streams from `data/cameras/`, draws the route geometry from trial 02 and builds the final table from all ten trials.
- **SIGMA-Fast-Slow.mp4** shows the first 20 seconds of the SIGMA allocation. The four separate drives start together on the video timeline. The upper panels continue at 1× simulation speed during inference. The lower panel shows the most recent accepted update. Camera observations and controller updates use simulation timestamps. Request and reply times are estimated by mapping service file times onto the recorded simulation clock. These are per-drive service events, not an end-to-end measurement of concurrent cloud queueing.

The camera inputs are resized and sampled at 10 Hz. In `scene.npz`, the per-drive keys store initial reference paths. Each service event contains an image, detector boxes, a SAM mask, the decision tree action and four times in seconds from the route start. Yellow lines in the mask panel are a visualization of the lane markings. Neither rendering script changes the controller or the predictions.
