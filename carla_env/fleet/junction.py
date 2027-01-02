"""Town04-2: score the archived junction detection over each evaluation window."""

from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
FOLDER = DATA / "junction"
SEED = [20261220, 32, 2, 4, 2]


def plan(pose, ref, boxes, steps):
    """Constrained bicycle rollout on the eastbound approach, using the shared steering QP."""
    from qp import QP
    import geometry

    speed = 4.5
    ds = np.full(steps, speed * geometry.DT)
    x = pose[0] + np.r_[0, np.cumsum(ds)]
    # Only interpolate the outbound road. The same route returns from the south.
    approach = ref[: np.argmax(ref[:, 0]) + 1]
    if x[-1] > approach[-1, 0] or np.any(np.diff(approach[:, 0]) < 0):
        raise ValueError("Rollout extends outside the straight approach")
    target = np.interp(x, approach[:, 0], approach[:, 1])
    yaw = np.arctan(np.gradient(target, x))
    qp = QP(ds, [target], yaw, 0, 0.15 * geometry.DT)
    qp.equal(pose[1:], (np.array([qp.idx[0], qp.h[0]]), 1))
    qp.step(qp.idx, ds, yaw[:-1], np.sin(yaw[:-1]), np.cos(yaw[:-1]))
    qp.limit(target - 1.55, target + 1.55, (qp.idx, 1))
    # Reuse the unconstrained optimum only if it satisfies every obstacle bound.
    # This avoids solver rounding noise from inactive constraints on very straight roads.
    nominal = qp.solve()
    if nominal is None:
        raise ValueError("Infeasible reference")
    feasible = True
    # Check longitudinal overlap at four vehicle stations, as in the parking rollout.
    for box in boxes:
        lo, hi = box.min(0), box.max(0)
        left = box[:, 1].mean() > np.interp(box[:, 0].mean(), x, target)
        for offset, radius in ((-2.37, 1.082), (0.03, 1.082), (2.43, 1.082), (3.78, 0.925)):
            use = (x + offset >= lo[0] - 1.82) & (x + offset <= hi[0] + 1.82)
            if use.any():
                sign = 1 if left else -1
                bound = (lo[1] if left else -hi[1]) - radius - 0.10
                lateral = nominal[qp.idx[use]] + offset * nominal[qp.h[use]]
                if np.any(sign * lateral > bound):
                    feasible = False
                qp.upper(bound, (qp.idx[use], sign), (qp.h[use], sign * offset))
    solution = nominal if feasible else qp.solve()
    if solution is None:
        raise ValueError("No feasible approach path")
    path = np.c_[x, solution[qp.idx], solution[qp.h]]
    return path, geometry.tracking_cost(path, ref, speed)


def score(steps):
    """Use the same frame, parked cars, QP and seed as the standalone junction check."""
    import geometry

    r = json.loads((FOLDER / "observation.json").read_text())
    if sha256((FOLDER / r["frame"]).read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError("Town04-2 camera frame differs from the saved observation")
    layout = json.loads((DATA / "2-02.json").read_text())
    ref = np.array(layout["ref"])
    cars = np.array(json.loads((FOLDER / "boxes.json").read_text()))
    candidates = [h for h in r["matched"] if h["edge"]["goc"] >= 0.5 and h["edge"]["msp"] < 0.8]
    if not candidates or any(h["edge"] not in r["detections"] for h in candidates):
        raise ValueError("Missing eligible Town04-2 detection")
    pose = np.array(r["pose"])

    # A given detection may overlap several projections. Use the nearest image center.
    def distance(m):
        center = np.array(m["edge"]["box"]).reshape(2, 2).mean(0)
        return np.linalg.norm(m["pixel"] - center)

    unique = {}
    for m in sorted(candidates, key=distance):
        unique.setdefault(tuple(m["edge"]["box"]), m)
    matches = list(unique.values())
    fixed = np.delete(cars, [m["id"] for m in matches if "id" in m], axis=0)
    raw = [np.array(m["polygon"]) if "polygon" in m else cars[m["id"]] for m in matches]
    seed = np.random.SeedSequence(SEED)
    obs = [geometry.sample(b, s, pose) for b, s in zip(raw, seed.spawn(len(raw)))]

    def expand(b, margin):
        edges = np.diff(b[:3], axis=0)
        axes = edges / np.linalg.norm(edges, axis=1)[:, None]
        return b + margin * np.sign((b - b.mean(0)) @ axes.T) @ axes

    def evaluate(boxes):
        return plan(pose, ref, [*fixed, *boxes], steps)

    local = [expand(b, 0.513) for b in obs]
    path, cost = evaluate(local)
    fit = json.loads((FOLDER / "range.json").read_text())
    margins = [
        float(np.interp(np.linalg.norm(b.mean(0) - pose[:2]), fit["centers_m"], fit["q90_m"]))
        for b in obs
    ]
    sigma_path, sigma_cost = evaluate([expand(b, m) for b, m in zip(obs, margins)])
    if min(cost, sigma_cost) <= 0:
        raise ValueError("Undefined relative gain")
    weights, costs = [], []
    for bits in itertools.product([0, 1], repeat=len(obs)):
        boxes = [b if bit else e for bit, b, e in zip(bits, obs, local)]
        costs.append(evaluate(boxes)[1])
        weights.append(
            float(
                np.prod(
                    [
                        1 - m["edge"]["msp"] if bit else m["edge"]["msp"]
                        for bit, m in zip(bits, matches)
                    ]
                )
            )
        )

    def draw(stream):
        boxes = [geometry.sample(b, s, pose, True) for b, s in zip(obs, stream.spawn(len(obs)))]
        return evaluate(boxes)[1], np.array(boxes)

    # First reproduce the original 32 plans. Then vary the residuals at the
    # same observation using 30 batches, as for the other three routes.
    sampled, sample_boxes = zip(*(draw(stream) for stream in seed.spawn(32)))
    batches = []
    for number in range(2026121701, 2026121731):
        streams = np.random.SeedSequence(number).spawn(4)[3].spawn(32)
        batches.append([draw(stream)[0] for stream in streams])
    return dict(
        seed=SEED,
        steps=steps,
        batch_seeds=list(range(2026121701, 2026121731)),
        batch_costs=batches,
        ocp=float(100 * np.dot(weights, 1 - np.array(costs) / cost)),
        sigma=float(100 * np.mean(1 - np.array(batches) / sigma_cost)),
        historical_sigma=float(100 * np.mean(1 - np.array(sampled) / sigma_cost)),
        frame=r["frame"],
        stamp=r["stamp"],
        hits=[m["edge"] for m in matches],
        targets=[m["kind"] for m in matches],
        detected=len(r["detections"]),
        matched=len(r["matched"]),
        baseline=cost,
        kitti_margins=margins,
        sigma_baseline=sigma_cost,
        weights=weights,
        branch_costs=costs,
        sample_costs=sampled,
        sample_boxes=np.array(sample_boxes).tolist(),
        pose=pose.tolist(),
        sigma_path=sigma_path.tolist(),
        path=path.tolist(),
        raw_boxes=[b.tolist() for b in raw],
        reason="planned",
    )


def load_score(path, steps):
    """Read the trace and recompute the gains from its recorded costs."""
    r = json.loads(path.read_text())[str(steps)]
    samples = np.array(r["batch_costs"])
    costs, weights = np.array(r["branch_costs"]), np.array(r["weights"])
    if (
        r["steps"] != steps
        or not r["targets"]
        or samples.shape != (30, 32)
        or len(r["sample_costs"]) != 32
        or costs.shape != (2 ** len(r["targets"]),)
        or weights.shape != costs.shape
        or not np.isclose(weights.sum(), 1)
        or not min(r["baseline"], r["sigma_baseline"]) > 0
    ):
        raise ValueError("Incomplete Town04-2 forecast")
    scores = {
        "ocp": float(weights @ (1 - costs / r["baseline"]) * 100),
        "sigma": float((1 - samples / r["sigma_baseline"]).mean() * 100),
    }
    for method, gain in scores.items():
        if not np.isfinite(gain) or not np.isclose(gain, r[method], rtol=0, atol=1e-10):
            raise ValueError(f"Town04-2 {method} gain differs from its cost trace")
    # The last branch removes every margin. Use the common KITTI local cost.
    scores["real"] = float(100 * (1 - costs[-1] / r["sigma_baseline"]))
    return scores


if __name__ == "__main__":
    import sys

    records = {steps: score(steps) for steps in (30, 40, 50)}
    path = Path(sys.argv[1]) / "junction.json"
    path.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    for steps in records:
        print("Town04-2", steps, load_score(path, steps), flush=True)
