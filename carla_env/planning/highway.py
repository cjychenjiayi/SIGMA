"""Score the current Town06 pair on CPU while ROS continues to control the car."""

from contextlib import contextmanager
import multiprocessing as mp
import json
import secrets
import time
import numpy as np
from straight import candidate
from geometry import sample, bins, tracking_cost


def rollout(job):
    """Return the lowest-cost feasible candidate for one sampled obstacle configuration."""
    state, boxes, ref, group = job
    frame = dict(ego_state_map=state[:3], ego_speed_mps=state[3], initial_steer_rad=state[4])
    if not (0.5 <= state[3] <= 8 and abs(state[4]) <= 0.5):
        return None
    plans = []
    # Town06 corridor alternatives, identical for both branches.
    for first in [set(), {7, 8}] if group == 0 else [set()]:
        for second in [set(), {4}, {4, 6}]:
            a = candidate(group + 1, frame, boxes, {2, 3, 9, 10} | first | second, ref, 6.0)
            if a:
                plans.append(a)
    if not plans:
        return None
    best = min(plans, key=lambda a: a["cost"])
    return np.asarray(best["states"])


def window_scores(paths, ref, target_x):
    """All branches use the same clock, anchored to the local prediction."""
    if paths[0] is None:
        return [None] * len(paths), None
    local = paths[0]
    start = 0
    if target_x is not None:
        if not local[0, 0] < target_x <= local[-1, 0]:
            return [None] * len(paths), None
        # At 0.1 s per step, 35 intervals span 3.5 s and require 36 poses.
        # Place the target near the midpoint, clamping the start to the route.
        closest = int(np.argmin(abs(local[:, 0] - target_x)))
        start = max(0, min(closest - 17, len(local) - 36))
    end = start + 35
    if end >= len(local):
        return [None] * len(paths), None
    # Town06 odometry averaged 5.61 and 6.11 m/s over the 3.5 s approach
    # near x=130 m in the local and assisted runs. Use 6 m/s as a cruise
    # approximation, not a fixed conversion of the RDA target (4.2).
    scores = [
        float(tracking_cost(p[start : end + 1], ref, 6.0))
        if p is not None and len(p) > end
        else None
        for p in paths
    ]
    info = dict(target_x=target_x, steps=[start, end], local_x=local[[start, end], 0].tolist())
    return scores, info


def evaluate(pool, d, ids, seed, look_forward):
    """Sample each target independently and score the resulting plans against the local plan."""
    pose = d["pose"]
    group = int(d["group"])
    ranges = np.linalg.norm(d["raw"][ids].mean(axis=1) - pose[:2], axis=1)
    if any(int(r // 5) not in bins for r in ranges):
        return dict(gain=None, valid=0, skipped="outside calibrated range")
    local = d["local"].copy()
    ref = d["ref"]
    state = [*pose, float(d["speed"]), float(d["steer"])]
    # Job zero retains the local geometry. Each sample gets its own random stream.
    jobs = [(state, local, ref, group)]
    for s in np.random.SeedSequence(seed).spawn(32):
        boxes = local.copy()
        for i, sub in zip(ids, s.spawn(len(ids))):
            boxes[i] = sample(d["raw"][i], sub, pose)
        jobs.append((state, boxes, ref, group))
    paths = pool.map(rollout, jobs, chunksize=1)
    target = float(local[ids, :, 0].mean(axis=1).min()) if look_forward else None
    scores, window = window_scores(paths, ref, target)
    base = scores[0]
    valid = sum(v is not None for v in scores[1:])
    gain = None
    if base and valid == 32:
        mean = float(np.mean(scores[1:]))
        # Numerical ties between two QPs must not request cloud service.
        gain = 0.0 if np.isclose(mean, base, rtol=1e-7, atol=1e-9) else 100 * (1 - mean / base)
    return dict(gain=gain, window=window, local=base, valid=valid, seed=seed, costs=scores[1:])


@contextmanager
def engine(io, seed, deny, look_forward=True):
    seed = seed if seed is not None else secrets.randbits(32)
    with mp.Pool(10) as pool:

        def process():
            path = io / "perception.json"
            if not path.exists():
                return
            row = json.loads(path.read_text())
            path.unlink()
            t = time.monotonic()
            seq = row["seq"]
            row.update(gain=None, accept=False)
            if row["ids"]:
                with np.load(io / f"{seq}.npz") as d:
                    row.update(evaluate(pool, d, row["ids"], seed + seq, look_forward))
                    row["requested"] = row["gain"] is not None and row["gain"] > 0
                    row["accept"] = not deny and row["requested"]
                    if row["accept"]:
                        import cv2
                        from traffic_tree import consult

                        prompts = [row["targets"][str(k)]["edge"]["box"] for k in row["ids"]]
                        row["epg_s"] = time.monotonic() - t
                        row["tree"] = consult(
                            d, cv2.imread(str(io / f"{seq}.png")), prompts, row["ids"]
                        )
                        row["accept"] = row["tree"]["action"] in ("left", "right")
                        row["corrections"] = d["raw"][row["ids"]].mean(axis=1).tolist()
            row["reason"] = (
                "no ODCT match"
                if not row["ids"]
                else row.get("skipped", "incomplete plans")
                if row["gain"] is None
                else "nonpositive gain"
                if row["gain"] <= 0
                else "service denied"
                if deny
                else row["tree"]["action"]
            )
            row.setdefault("epg_s", time.monotonic() - t)
            with (io / "decisions.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            print(
                seq,
                row["ids"],
                row["gain"],
                row.get("valid"),
                round(row["epg_s"], 2),
                flush=True,
            )
            (io / "reply.tmp").write_text(json.dumps(row))
            (io / "reply.tmp").replace(io / "reply.json")

        yield process
