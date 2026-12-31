"""Select one evaluation interval on the predicted local path for all branches."""

import os
import numpy as np

STEPS = 35  # 3.5 s on the planner's 0.1 s grid.


def window(local, target=None, axis=None, lead_steps=None):
    """Locate the encounter by station on straights or by nearest point on turns."""
    if len(local) <= STEPS:
        raise ValueError("Local prediction shorter than evaluation window")
    # Center the interval at predicted passage unless a sensitivity run overrides it.
    if lead_steps is None:
        lead_steps = int(os.environ.get("SIGMA_LEAD_STEPS", STEPS // 2))
    if lead_steps < 0:
        raise ValueError("Negative look-forward lead")
    start = 0
    if target is not None:
        if axis is None:
            distance = np.linalg.norm(local[:, :2] - target, axis=1)
        else:
            if not local[0, axis] < target <= local[-1, axis]:
                raise ValueError("Target outside the predicted approach")
            distance = abs(local[:, axis] - target)
        start = int(np.clip(np.argmin(distance) - lead_steps, 0, len(local) - STEPS - 1))
    return start, start + STEPS
