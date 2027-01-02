# Four vehicles sharing one or two cloud slots

[Watch the comparison](../../planning/media/SIGMA.mp4) · [View the observations](../../planning/media/SIGMA-Fleet-Light.png)

## Reproduce Tables VII and VIII

We evaluate 3, 4 and 5 s windows with each slot budget. Each window starts at the decision point and determines how much of the predicted trajectory contributes to the gain. We measure driving performance over the full route.

| Paper | Output | Setting |
| --- | --- | --- |
| VII(a) | `VIIa.csv`, `VIIa_paper.csv` | At 4 s, compare the OCP and SIGMA estimates with `real`, the gain from replanning with ground-truth boxes. |
| VII(b) | `VIIb.csv` | Compare seven policies across the three windows and their equally weighted average for each budget. |
| VIII | `VIII.csv` | Compare full-route driving with two slots at 4 s and one slot at 5 s. |

Use Linux, Python 3.13, g++, and the DejaVu Sans fonts. From the repository root, install the dependencies once in a virtual environment.

```bash
python -m pip install -r carla_env/fleet/requirements.txt
bash carla_env/fleet/run.sh all
```

This CPU command replans from the supplied detections, evaluates seven policies on the recorded trajectories and creates the English video and results figure. Outputs go to `carla_env/fleet/outputs/`. Set `FLEET_OUT` to choose a different directory. The renderer reads the individual trial 02 camera streams and draws the measured paths, timing and labels at 10 Hz. The figures in the opening chapter show the fixed inputs and predicted paths.

- `tables` uses the archived scores and tracks. Only NumPy and pandas are needed.
- `junction` runs the Town04-2 check alone and writes `junction.json`.
- `forecast` also solves the motion planning problems and writes the per-draw scores.
- `video` builds both videos and result figures using the archived scores.
- `all` recalculates the scores first and produces the same outputs.

## From observations to allocation

The four decision points are aligned for scheduling. Each vehicle has a fixed observation, pose and reference in the comparison. The planter is beside the parked cars in Town04-1. The sign in Town04-2 leaves the path unchanged.

1. **Estimate gain.** For each affected route, OCP weights possible margin removals by known-class confidence. SIGMA samples a joint geometric residual independently per matched box from the corresponding KITTI range bin. Each of 30 batches has 32 draws per route. Each seed varies the sampled geometry. Failed turns count as zero gain. See `forecast.py`, `data/forecast.npz` and `VIIa.csv`.
2. **Allocate slots.** Rank positive gains for OCP and SIGMA. At 4 s both serve Town03 first. OCP then serves Town04-1 and SIGMA serves Town06. EDF uses time to the nearest inflated obstacle. EARN checks the local path once over 4.5 s at 0.3 s intervals, with a 3 m proximity and 5 m progress requirement. For FIFO, enumerate all 24 arrival orders for ODCT and the six orders for OCP after excluding Town04-2. Serve the first eligible requests up to the slot limit, skipping nonpositive gains for OCP. Local only uses RDA throughout. See `orders.csv` for every allocation.
3. **Score the allocation.** The window sets the cost interval after the decision point. For each selected route, evaluate 100 × (1 − corrected cost / local cost) with ground-truth boxes and the same KITTI-based local reference. Unserved routes score zero. Average over Town03, Town06 and Town04-1. Both slot budgets use the same 3, 4 and 5 s windows. Each average weights the three windows equally. See `VIIb.csv`. For the separate calibration check, `calibration.csv` compares both estimators with matching margins on nine route–window pairs.

### Reading Table VII(a)

`VIIa_paper.csv` follows the paper's layout and reports gains in percent at 4 s. `VIIa.csv` retains full precision with one scenario per row.

| Scenario | Town03 | Town06 | Town04-1 | Town04-2 |
| --- | ---: | ---: | ---: | ---: |
| OCP | 54.94 | 27.41 | 34.55 | 0.00 |
| SIGMA | 54.61 | 42.15 | 3.73 | 0.00 |
| Real | 55.08 | 40.46 | 5.19 | 0.00 |

OCP and SIGMA use their own estimates to rank vehicles. **Real** measures the reduction in tracking cost when the obstacle boxes are corrected. From the same vehicle state, compute the local cost with KITTI-based margins and the corrected cost with uninflated ground-truth boxes. Use the same reference trajectory and evaluation interval for both plans.

```text
Real (%) = 100 × (1 − corrected cost / local cost)
```

For Table VII(b), use the gain for the selected routes at each window and zero for unserved routes. With two slots at 4 s, OCP selects Town03 and Town04-1 for a mean gain of 20.09%. SIGMA selects Town03 and Town06 for 31.85%. The calculation uses the unrounded values in `scores.csv`.

### Town04-2 in Table VII(a)

Run `bash carla_env/fleet/run.sh junction` from the repository root. The [trial 02 frame](data/junction/front-12.322729.jpg) and [UnSniffer detection](data/junction/observation.json) capture the approach to the intersection. At 4.5 m/s, the car travels 13.5, 18 and 22.5 m in 3, 4 and 5 s. The sign is about 58 m ahead. Its inflated box leaves the approach clear.

[junction.py](junction.py) tests both OCP branches and reproduces the original 32 SIGMA samples. It then evaluates 30 batches of 32 draws at the same observation for Table VII(a). The [cost trace](data/junction.json) contains the branch weights, sampled boxes for the original batch and per-draw costs. A missing detection stops the check.

The allocation comparison uses the three paired routes. Town04-2 remains a shared drive and can occupy a slot under ODCT + FIFO.

## Full-route measurements

All seven policies select from the same 70 CARLA drives recorded with ROS and RDA. Each of the ten trials contains a local and an assisted drive for each of Town03, Town06 and Town04-1, plus one shared drive for Town04-2.

`data/tracks.npz` keys are trial_scene_assisted (0 local, 1 assisted). Columns are seconds, x, y, reference error in metres and cloud update count. See `measure.track` for the start clocks and finish lines. `drives.csv` retains one row per drive.

- Time is elapsed simulation time to the finish line. Length sums consecutive planar displacements.
- ADE is the mean Euclidean distance at shared timestamps rounded to 0.01 s. Gap averages nearest-segment distance weighted by distance traveled. Each compares with the other nine assisted drives on the same route. Both are in centimetres.
- In `orders.csv`, MeanCTE and MaxCTE are the time-sample mean and maximum distance to the fixed reference polyline in metres.
- `VIII.csv` reports Gap, fleet distance and mean travel time together with ADE for two slots and MaxCTE for one slot. Fleet distance (FDist, `fleet_m`) sums all four drives in each trial, including Town04-2, then averages these totals over ten trials. Error metrics and mean travel time (MTime, `Time_s`) average over Town03, Town06 and Town04-1 in the same trials. MaxCTE averages the peak distance to the reference path in each drive. `VIII_all.csv` provides all six driving metrics and four-vehicle totals for both budgets. In both files, columns without a prefix use two slots at 4 s and columns with the `one_` prefix use one slot at 5 s. These windows illustrate different choices of the second and sole vehicle, respectively. The window affects selection only. Each metric covers the drive from spawn to finish. For each trial, `four.csv` sums the four vehicles’ distances and individual travel times, then averages the totals across trials.

## Timing of the first Town06 request

Table IX reports the mean of ten timed runs after warm-up. The 32 parallel MPC rollouts took 0.44 s with 12 workers on an Intel Core i7-12700KF. After selection, uploading a 133,819-byte image at 49.1 Mbit/s takes an estimated 0.02 s. SAM and UnSniffer ran concurrently on an RTX 3090 and took 0.83 s together. The estimated upload and computation time was 1.29 s. In ten CARLA trials the vehicle took 3.81 s on average to draw level with the inflated barrier after the request.

For a live drive the detector and SAM run in sequence on the same host. The controller logs the age of the accepted guidance in simulation time. For Town04-1, subtract the camera `stamp` in `assisted/reply.json` from the update time in `assisted/summary.json`. The controller requires an age below 2.5 s and a position before y = 53 m. The service assignment is fixed before this drive. For Town04-2, `junction.json` records zero planning gain across the three windows, so the vehicle continues locally.

## Collect new drives

Follow the [single-vehicle setup](../README.md) first, including Docker, the ROS bridge, RDA, the GPU environment and checkpoints. Activate the CPU environment, install the fleet requirements above and check that `patch` and `flock` are on your PATH. Run from the repository root with a new output directory. The live mode keeps the allocation inputs fixed while collecting new local and assisted branches.

```bash
export FLEET_OUT="$HOME/sigma-fleet-live"
bash carla_env/fleet/run.sh prepare
bash carla_env/fleet/run.sh live
```

The optional `prepare` step applies the fleet patch to a working copy. The `live` command runs the scenarios sequentially, records 70 drives and generates the tables.

**Service assignment.** A completed, collision-free drive stays in its assigned branch even if the car accepts no cloud update. In `drives.csv`, `assisted` records the assignment and `updates` counts accepted updates. Town03 trial 03 has `assisted=1` and `updates=0`. The [standalone video demo](../README.md) requires an accepted update to display its inference panels.

**Restart.** With the same environment and `FLEET_OUT`, rerun `live` to reuse completed drives. A collision, missed endpoint, incomplete log or cloud update during a local drive stops collection. After inspecting the logs, use `bash carla_env/fleet/run.sh resume` to archive the affected branch under `$FLEET_OUT/attempts/<trial>/` and retry it. Use a fresh output directory after changing the source or configuration. Unset `FLEET_OUT` before running the archived comparison.

### Controller settings

The controllers use a 0.25 s prediction step and the target speeds below (m/s). We compute trajectory metrics from odometry.

| Route | Horizon (steps) | ws / wu | Reference speed |
| --- | ---: | --- | --- |
| Town03 | 10 | 0.05 / 0.2 | 3.0 |
| Town06 | 18 | 0.2 / 0.2 | Initially 4.2, then service-dependent |
| Town04-1 | 18 | 0.2 / 1.4 | 4.5 |
| Town04-2 | 18 | 0.2 / 0.2 | 4.5 |

In [Town06](live/fleet.patch), accepting the first update sets the target to 4.7. Without it, the controller sets 3.5 when 155 < x < 190 m and retains that target until another change. Travel time therefore includes the speed response as well as the detour. Check `logs/control` for the transitions. [Town04-1](live/Town04/drive.sh) overrides the YAML value of wu at launch.

## Video inputs and timing

Run `bash carla_env/fleet/run.sh video` from the repository root to render both videos from the recorded streams.

- **SIGMA.mp4** compares OCP and SIGMA using six camera streams from trial 02 in `data/cameras/`. The final table shows the two-slot results from Table VIII at 4 s, averaged over ten trials.
- **SIGMA-Fast-Slow.mp4** aligns the first 20 seconds of four recorded drives. The upper panels show each drive at 1× speed. The lower panel shows the latest accepted update. Camera and controller events use simulation timestamps. Request and reply times are estimated from service file timestamps on each drive’s simulation clock.

The camera inputs are resized and sampled at 10 Hz. In `scene.npz`, the per-drive keys store initial reference paths. Each service event contains an image, detector boxes, a SAM mask, the decision tree action and four times in seconds from the route start. Yellow lines in the mask panel are a visualization of the lane markings.
