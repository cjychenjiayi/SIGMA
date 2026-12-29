# Town06 forward simulation demo

At the Town06 decision point, the local planner leaves extra space around a barrier and a traffic cone. How much could the vehicle improve its path if cloud perception resolved their geometry? This example reproduces the Town06 entry for SIGMA in Table VII(a) of the revised manuscript.

## Run

From the repository root, with Python and NumPy installed:

```sh
python planning/forward_sim/demo.py
```

```text
Town06 | 30 seeds x 32 plans | 3.5 s
First seed 2026121701: 15.7651%
Mean estimated planning gain: 15.07%
```

## How the estimate is computed

For each seed, SIGMA samples 32 possible scenes. It draws a joint position, size and orientation error independently for each obstacle from KITTI detections at a similar range. Each sampled pair of boxes stays fixed while [RDA](https://doi.org/10.1109/LRA.2023.3242138) replans. The resulting boxes and controls are stored in [town06.npz](town06.npz), so the demo runs without CARLA or an MPC solver.

The script applies each sequence of speed and steering commands to a kinematic bicycle model for 35 steps of 0.1 s. It scores the resulting path and the local path against the same reference, using lateral distance, heading error and speed error.

For each plan, the gain is `100 × (1 − sampled tracking cost / local tracking cost)`. Averaging the 32 gains gives one estimate. Averaging over 30 seeds gives **15.07%**, the estimated reduction in tracking cost over the 3.5 s window. Full-route travel time and distance are evaluated separately.

[Watch the four-vehicle comparison](../media/SIGMA.mp4)
