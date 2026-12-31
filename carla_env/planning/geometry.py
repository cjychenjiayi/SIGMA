"""Recorded turn geometry and independent KITTI residuals in five-metre bins."""

from pathlib import Path
import numpy as np

base = Path(__file__).parent
with np.load(base / "turn.npz") as geometry:
    (
        ref,
        goal,
        truck_pose,
        truck_body,
        fixed,
        physical,
        truth,
        VEHICLE_FOOTPRINT,
        trigger,
        tt,
        lead,
    ) = (
        geometry[name]
        for name in (
            "ref",
            "goal",
            "truck_pose",
            "truck_body",
            "fixed",
            "physical",
            "truth",
            "VEHICLE_FOOTPRINT",
            "trigger",
            "tt",
            "lead",
        )
    )
errors = np.load(base / "errors.npy")
bins = {int(d): errors[errors[:, 0] // 5 == d, 1:] for d in np.unique(errors[:, 0] // 5)}


def rotation(t):
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def moving(x, dt):
    """Align the truck motion template to the ego crossing at x = -13.5 m."""
    tq = trigger + (np.arange(len(x)) - np.flatnonzero(x < -13.5)[0]) * dt
    return [np.interp(tq, tt, col) for col in lead.T]


def sample(poly, seed, ego, invert=False):
    """Draw one range-matched KITTI residual and rotate it into the map frame."""
    center = poly.mean(0)
    # Select a 5 m range bin. Residuals encode two center offsets (m),
    # two size errors (m) and a heading error (rad).
    pool = bins[int(np.linalg.norm(center - ego[:2]) // 5)]
    edges = np.diff(poly[:3], axis=0)
    size = np.linalg.norm(edges, axis=1)
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        error = pool[rng.integers(len(pool))]
        delta = error[2:4]
        if size[0] < size[1]:
            delta = delta[::-1]
        if min(size + delta) > 0:
            break
    else:
        raise ValueError("No positive rectangle")
    angle = (error[4] + np.pi / 2) % np.pi - np.pi / 2
    shift = error[:2] @ rotation(ego[2])
    if invert:
        if min(size - delta) <= 0:
            return sample(poly, seed.spawn(1)[0], ego, True)
        delta, angle, shift = -delta, -angle, -shift
    unit = edges / size[:, None]
    return (
        (poly - center) @ unit.T @ np.diag((size + delta) / size) @ unit @ rotation(angle)
        + center
        + shift
    )


DT = 0.1


def tracking_cost(path, ref, speed):
    """Project each state onto the closest reference segment."""
    edge = np.diff(ref, axis=0)
    valid = np.linalg.norm(edge, axis=1) > 1e-6
    edge = edge[valid]
    offset = path[1:, None, :2] - ref[:-1][valid]
    u = np.clip((offset * edge).sum(2) / (edge**2).sum(1), 0, 1)
    dist2 = ((offset - u[..., None] * edge) ** 2).sum(2)
    angle = np.arctan2(edge[:, 1], edge[:, 0])[dist2.argmin(1)]
    delta = path[1:, 2] - angle
    heading = np.arctan2(np.sin(delta), np.cos(delta))
    velocity = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1) / DT
    return 0.1 * (dist2.min(1) + heading**2).sum() + 0.2 * ((velocity - speed) ** 2).sum()
