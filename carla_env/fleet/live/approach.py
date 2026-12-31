"""Time to the target station from current odometry and the supplied route."""

import numpy as np

LEAD_SECONDS = 5.0


def remaining(route, pose, target, speed):
    """Estimate time along the route. No future driven poses are used."""
    if speed <= 0:
        return np.inf
    ref = np.asarray(route, dtype=float)[:, :2]
    # The turn reference contains small backward jumps at waypoint joins.
    # Average adjacent triples for station estimates only, never for the MPC.
    ref = np.vstack((ref[0], (ref[:-2] + ref[1:-1] + ref[2:]) / 3, ref[-1]))
    edges = np.diff(ref, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    stations = np.r_[0, np.cumsum(lengths)]

    def station(point):
        delta = np.asarray(point)[:2] - ref[:-1]
        t = np.clip((delta * edges).sum(1) / np.maximum(lengths**2, 1e-12), 0, 1)
        j = np.linalg.norm(delta - t[:, None] * edges, axis=1).argmin()
        return stations[j] + t[j] * lengths[j]

    return float((station(target) - station(pose)) / speed)


def approach_speed(rows, stamp, fallback):
    """Use the last half second of odometry to suppress short acceleration spikes."""
    samples = [row for row in rows if stamp - 0.5 < row[0] <= stamp]
    if len(samples) < 2:
        return fallback
    return float(np.mean([np.hypot(r[3], r[4]) for r in samples]))


def turn_ahead(ref, pose, distance):
    """Check the last 5 m of the visible route for a heading change over 30 degrees."""
    route = ref[np.argmin(np.linalg.norm(ref - pose[:2], axis=1)) :]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    tail = route[np.searchsorted(arc, max(0, distance - 5)) : np.searchsorted(arc, distance) + 1]
    if len(tail) < 2:
        return False
    heading = np.arctan2(*(tail[-1] - tail[0])[::-1])
    return bool(np.cos(heading - pose[2]) < np.cos(np.pi / 6))
