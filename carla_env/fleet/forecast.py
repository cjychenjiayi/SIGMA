"""Replan at a fixed observation. Sample only the hidden obstacle geometry."""

import csv, itertools, os, multiprocessing as mp
from pathlib import Path
import numpy as np
import geometry, turn, straight, planter

out = Path(os.environ["FLEET_OUT"])
data = dict(np.load("data/forecast.npz"))
scenes = {"Town03": [0, 1], "Town06": [8, 9], "Town04-1": [-1]}
windows = (30, 40, 50)


def rollout(s, boxes):
    k = s[:6]
    pose, speed, steer = [data[k + key] for key in ("pose", "speed", "steer")]
    if k == "Town03":
        # The fixed observation precedes the bend by seven metres.
        return np.array(
            turn.plan(*boxes, ego=pose, speed=float(speed), steer=float(steer), turn_distance=7.0)[
                "path"
            ]
        )
    if k == "Town04":
        return np.array(planter.plan(boxes[0], data[k + "raw"][0], pose)["path"])
    polys = data["road6"].copy()
    polys[[8, 9]] = boxes
    frame = dict(
        ego_state_map=pose,
        ego_speed_mps=speed,
        initial_steer_rad=steer,
    )
    for speed in (6.0, 5.0, 4.2, 3.4):
        choices = [
            straight.candidate(1, frame, polys, {2, 3, 9, 10} | a | b, data["lane6"], speed)
            for a in (set(), {7, 8})
            for b in (set(), {4}, {4, 6})
        ]
        valid = [x for x in choices if x]
        if valid:
            break
    if not valid:
        raise ValueError("No feasible highway plan")
    return np.array(min(valid, key=lambda x: x["cost"])["states"])


def costs(s, path):
    k = s[:6]
    v = data[k + "v"]
    return np.array(
        [
            geometry.tracking_cost(path[: n + 1], data[k + "ref"], v[:n] if v.ndim else v)
            for n in windows
        ]
    )


def deadlines(s, path, boxes):
    """Project the front bumper and the inflated corners onto the reference lane."""
    k = s[:6]
    ref = data[k + "lane"][:, :2]
    ref = ref[np.r_[True, np.linalg.norm(np.diff(ref, axis=0), axis=1) > 1e-6]]
    edges = np.diff(ref, axis=0)
    length = np.linalg.norm(edges, axis=1)
    unit = edges / length[:, None]
    x, y, yaw = path[0]
    points = np.vstack(([x + 3.78 * np.cos(yaw), y + 3.78 * np.sin(yaw)], *boxes))
    offset = points[:, None] - ref[:-1]
    along = np.clip((offset * unit).sum(2), 0, length)
    nearest = np.linalg.norm(offset - along[:, :, None] * unit, axis=2).argmin(1)
    pos = np.r_[0, np.cumsum(length)][nearest] + along[np.arange(len(points)), nearest]
    speed = float(data[k + "speed"]) if s == "Town03" else float(data[k + "v"])
    deadline = (min(pos[1:]) - pos[0]) / speed
    # EARN checks every 0.3 seconds over its first 4.5 seconds.
    centers = data[k + "centers"].copy()
    centers[scenes[s]] = boxes.mean(1)
    seg = path[:46:3, :2]
    near = np.linalg.norm(seg[:, None] - centers, axis=2).min()
    dist = np.linalg.norm(seg[-1] - seg[0])
    return deadline, near, dist if near <= 3 and dist >= 5 else 0.0


def hypotheses(seed):
    streams = dict(zip(["Town06", "Town03", "Town04-1"], np.random.SeedSequence(seed).spawn(3)))
    for s in scenes:
        k = s[:6]
        obs = data[k + "obs"]
        for j, t in enumerate(streams[s].spawn(32)):
            children = [t] if len(obs) == 1 else t.spawn(len(obs))
            yield (
                s,
                j,
                np.array(
                    [geometry.sample(b, u, data[k + "pose"], True) for b, u in zip(obs, children)]
                ),
            )


def simulate(job):
    s, j, b = job
    try:
        return s, j, costs(s, rollout(s, b)), ""
    except ValueError as e:
        if str(e) != "infeasible turn":
            raise
        return s, j, None, str(e)


if __name__ == "__main__":
    base = {}
    with (out / "scores.csv").open("w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["scene", "steps", "ocp", "realized", "deadline", "near", "earn", "matched_ocp"])
        for s in scenes:
            k = s[:6]
            obs, local, c = [data[k + x] for x in ("obs", "specified", "prob")]
            path = rollout(s, local)
            timing = deadlines(s, path, local)

            def semantic(local, path):
                den = costs(s, path)
                score = np.zeros(len(windows))
                # OCP removes the margin on the hypothesized subset of matched boxes.
                for bits in itertools.product([0, 1], repeat=len(c)):
                    if not any(bits):
                        continue
                    prob = np.prod(np.where(bits, 1 - c, c))
                    b = np.where(np.array(bits)[:, None, None], obs, local)
                    score += 100 * prob * (1 - costs(s, rollout(s, b)) / den)
                return score

            score = semantic(local, path)
            calibrated = semantic(data[k + "kitti"], rollout(s, data[k + "kitti"]))
            base[s] = costs(s, rollout(s, data[k + "kitti"]))
            realized = 100 * (1 - costs(s, rollout(s, data[k + "raw"])) / base[s])
            for h, g, r, m in zip(windows, score, realized, calibrated):
                w.writerow([s, h, g, r, *timing, m])
    with mp.Pool(min(12, os.cpu_count() or 1)) as pool, (out / "fleet_windows.csv").open("w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["seed", "scene", "draw", *(f"h{n}" for n in windows), "error"])
        for seed in range(2026121701, 2026121731):
            for s, j, v, error in pool.map(simulate, hypotheses(seed), chunksize=1):
                gains = np.zeros(len(windows)) if error else 100 * (1 - v / base[s])
                w.writerow([seed, s, j, *gains, error])
            print("Completed batch", seed - 2026121700, flush=True)
