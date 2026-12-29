"""Town06 forward simulation demo with stored MPC control sequences."""
from pathlib import Path
import numpy as np

DT = 0.1
WHEELBASE = 2.87


def simulate(start, controls):
    """Advance each sampled plan from its decision state (x, y, yaw)."""
    path = [start]
    for velocity, steering in controls.transpose(2, 3, 0, 1):
        yaw = path[-1][..., 2]
        direction = np.stack((np.cos(yaw), np.sin(yaw),
                              np.tan(steering) / WHEELBASE), axis=-1)
        path.append(path[-1] + DT * velocity[..., None] * direction)
    return np.stack(path, axis=2)


def tracking_cost(path, ref, speed):
    """Project each state onto the closest reference segment."""
    edge = np.diff(ref, axis=0)
    valid = np.linalg.norm(edge, axis=1) > 1e-6
    edge = edge[valid]
    offset = path[1:, None, :2] - ref[:-1][valid]
    u = np.clip((offset * edge).sum(2) / (edge ** 2).sum(1), 0, 1)
    dist2 = ((offset - u[..., None] * edge) ** 2).sum(2)
    angle = np.arctan2(edge[:, 1], edge[:, 0])[dist2.argmin(1)]
    delta = path[1:, 2] - angle
    heading = np.arctan2(np.sin(delta), np.cos(delta))
    velocity = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1) / DT
    return 0.1 * (dist2.min(1) + heading ** 2).sum() + 0.2 * ((velocity - speed) ** 2).sum()


def gains(data):
    paths = simulate(data['start'], data['controls'])
    ref, speed = data['ref'], data['speed']
    local = tracking_cost(data['local'], ref, speed)
    costs = np.array([[tracking_cost(p, ref, speed) for p in batch] for batch in paths])
    return 100 * (1 - costs / local)


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('town06.npz')) as scene:
        values = gains(scene)
        print(f"Town06 | {values.shape[0]} seeds x {values.shape[1]} plans | 3.5 s")
        print(f"First seed {scene['seeds'][0]}: {values[0].mean():.4f}%")
        print(f"Mean estimated planning gain: {values.mean():.2f}%")
