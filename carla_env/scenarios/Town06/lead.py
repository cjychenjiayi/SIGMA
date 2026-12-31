"""Timing screen for the straight Town06 reference. No collision guarantee."""

import numpy as np


def available_seconds(x, speed, ref, boxes):
    # Check every box intersecting the existing lane ahead, not only ODCT targets.
    # Use the measured Tesla front overhang and half-width from the CARLA body.
    """Estimate time from the front bumper to the nearest obstacle in the current corridor."""
    front = x + 2.43
    gaps = []
    for p in boxes:
        near = float(p[:, 0].min())
        if near <= x:
            continue
        lane = np.interp(near, ref[:, 0], ref[:, 1])
        if p[:, 1].min() - 1.082 <= lane <= p[:, 1].max() + 1.082:
            gaps.append(near - front)
    return min(gaps, default=np.inf) / max(abs(speed), 0.5)
