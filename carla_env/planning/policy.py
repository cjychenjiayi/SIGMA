"""Map-specific choices for the CARLA demo. Distances are in ROS metres."""

import numpy as np

HALF_WIDTH = 1.082
LANE_WIDTH = 3.5


def choose(boxes, ids, ref, turn):
    """Check the turn corridor or compare lateral clearance around the first blocking group."""
    centers = boxes.mean(1)
    if turn:
        # The moving vehicle is tracked by the existing ROS controller.
        distance = np.linalg.norm(ref[:, None, :2] - centers, axis=2).min(0)
        radius = np.linalg.norm(boxes - centers[:, None], axis=2).max(1)
        conflict = bool(np.any(distance <= radius + HALF_WIDTH))
        return dict(action="follow_turn" if conflict else "keep", offset_m=distance.tolist())
    x = centers[:, 0]
    lo, hi = boxes.min(1), boxes.max(1)
    y = np.interp(x, ref[:, 0], ref[:, 1])
    # Search around this cluster, including nearby non-requested cars.
    nearby = (x >= x[ids].min() - 10) & (x <= x[ids].max() + 10)
    blocking = nearby & (lo[:, 1] <= y + HALF_WIDTH) & (hi[:, 1] >= y - HALF_WIDTH)
    if not blocking.any():
        return dict(action="keep", delta=0)
    k = int(np.where(blocking, x, np.inf).argmin())
    slab = (lo[:, 0] <= x[k] + 3.78) & (hi[:, 0] >= x[k] - 1.1)

    def gap(c):
        return float(np.maximum(lo[slab, 1] - c, c - hi[slab, 1]).min() - HALF_WIDTH)

    left, right = gap(y[k] + LANE_WIDTH), gap(y[k] - LANE_WIDTH)
    delta = 0 if max(left, right) <= 0 else (1 if right >= left else -1)
    return dict(
        action={0: "withhold", 1: "right", -1: "left"}[delta],
        delta=delta,
        blocker=k,
        left_m=left,
        right_m=right,
    )


def confirmed(target, prompt):
    """Require agreement between the detection prompt and a nonempty SAM mask."""
    # SAM returns x, y, width and height here. The prompt holds opposite corners.
    x, y, w, h = target["bbox"]
    area = max(0, min(x + w, prompt[2]) - max(x, prompt[0])) * max(
        0, min(y + h, prompt[3]) - max(y, prompt[1])
    )
    return (
        target["iou"] >= 0.3
        and target["quality"] >= 0.5
        and area >= 0.5 * w * h
        and target["area"] > 0
    )


def evaluate(local, raw, ids, ref, turn):
    """Test confirmed geometry with the tree's 10% size margin."""
    boxes = np.array(local, dtype=float, copy=True)
    for k in ids:
        polygon = np.asarray(raw[k])
        center = polygon.mean(0)
        boxes[k] = center + 1.1 * (polygon - center)
    return choose(boxes, ids, np.asarray(ref), turn)
