"""Evaluate the Town03 turn and send a confirmed update to the local controller."""

from pathlib import Path
import json
import time
import secrets
import numpy as np
import turn
from geometry import sample, tracking_cost


def plan(args):
    pose, v, steer, boxes = args
    try:
        p = turn.plan(*boxes, ego=pose, speed=v, steer=steer)
        return np.array(p["path"]), np.array(p["controls"])[:, 0]
    except (ValueError, IndexError, AssertionError):
        return None


def evaluate(pool, d, seed):
    """Compare one local plan with 32 samples over the same 35 control intervals."""
    pose = d["pose"]
    inputs = [d["local"]]
    # Keep the local plan first and draw independent noise for each obstacle.
    for stream in np.random.SeedSequence(seed).spawn(32):
        inputs.append([sample(ob, s, pose, True) for ob, s in zip(d["raw"], stream.spawn(2))])
    plans = pool.map(
        plan, [(pose, float(d["speed"]), float(d["steer"]), b) for b in inputs], chunksize=1
    )
    result = dict(
        seed=seed, valid=sum(p is not None for p in plans[1:]), local_ok=plans[0] is not None
    )
    if not all(p is not None for p in plans):
        return result
    path, v = plans[0]
    k = np.argmin(np.linalg.norm(path[:, :2] - d["local"][0].mean(0), axis=1))
    # Center the 35-step scoring window near the first obstacle on the local plan.
    start = max(0, int(k) - 17)
    costs = [
        float(tracking_cost(p[start : start + 36], turn.ref, v[start : start + 35]))
        for p, _ in plans
    ]
    if min(costs) < 0 or costs[0] < 1e-9 or not np.isfinite(costs).all():
        return result
    return dict(**result, start=start, costs=costs, gain=100 * (1 - np.mean(costs[1:]) / costs[0]))


def poll(pool, out: Path):
    """Submit a positive-gain match and forward only a confirmed turn decision."""
    io = out / "tmp"
    f = io / "match.json"
    if not f.exists():
        return
    row = json.loads(f.read_text())
    f.unlink()
    if len(row["hits"]) == 2 and all(row["hits"]):
        with np.load(io / f"{row['seq']}.npz") as d:
            started = time.monotonic()
            row.update(evaluate(pool, d, secrets.randbits(32)))
            row["epg_s"] = time.monotonic() - started
            if row.get("gain", 0) > 1e-5:
                from traffic_tree import consult

                row["tree"] = consult(
                    d, d["image"], [h["box"] for h in row["hits"]], [0, 1], turn.ref
                )
    with (out / "decisions.jsonl").open("a") as fp:
        print(json.dumps(row), file=fp)
    print(
        row["seq"],
        row["pose"],
        [bool(x) for x in row["hits"]],
        row.get("valid"),
        row.get("gain"),
        flush=True,
    )
    if row.get("tree", {}).get("action") == "follow_turn":
        # Publish by rename so the ROS loop never reads a partial reply.
        (io / "tmp.json").write_text(json.dumps(row))
        (io / "tmp.json").replace(io / "reply.json")
    else:
        (io / "busy").unlink(missing_ok=True)
