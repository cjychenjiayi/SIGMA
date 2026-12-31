"""Compute the paper metrics on independent CARLA drives. No temporal interpolation."""

import ast, csv, json
from pathlib import Path
import numpy as np
from statistics import mean
import os

data_root = Path(__file__).resolve().parent / "data"
root = Path(os.environ.get("FLEET_OUT", "outputs")).resolve()
runs = root / "runs"
scenes = ["Town03", "Town06", "Town04-1", "Town04-2"]
metrics = ["ADE_cm", "Gap_cm", "MeanCTE_m", "MaxCTE_m", "Length_m", "Time_s"]


def save(name, rows):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / name, "w") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def dist(a, b):
    v = np.diff(b, axis=0)
    l = (v * v).sum(1)
    ok = l > 1e-12
    b = b[:-1][ok]
    v = v[ok]
    l = l[ok]

    def segment(q):
        x = q[:, 0, None] - b[:, 0]
        y = q[:, 1, None] - b[:, 1]
        u = np.clip((x * v[:, 0] + y * v[:, 1]) / l, 0, 1)
        return np.sqrt(((x - u * v[:, 0]) ** 2 + (y - u * v[:, 1]) ** 2).min(1))

    return np.concatenate([segment(g) for g in np.array_split(a, max(1, len(a) // 60))])


def track(p, s):
    info = json.loads((p / "summary.json").read_text())
    movie = p / "tmp/movie"
    assert (
        info["checkpoint_reached"]
        and not info["collisions"]
        and not (movie / "collisions.jsonl").read_text().strip()
    ), p
    a = np.array(list(map(json.loads, (movie / "pose.jsonl").read_text().splitlines())))
    if s == "Town06":
        # Controller clock and state vector, as in the archived trajectory.txt.
        t = np.array(
            list(
                map(
                    ast.literal_eval,
                    next((p / "tmp").glob("output*.txt")).read_text().splitlines(),
                )
            )
        )
        a = t[:, [5, 0, 1]]
        end = a[:, 1] >= 214
        ref = np.loadtxt(
            runs / "src/env/scenarios/Town06/waypoints/vehicle_location_3.txt", delimiter=","
        )[:, :2] * [1, -1]
    else:
        if s == "Town03":
            start = json.loads((movie / "route.jsonl").open().readline())[0]
            ref = np.loadtxt(runs / "src/env/scenarios/Town03/waypoints/lane_2.txt", delimiter=",")[
                :, :2
            ] * [1, -1]
        else:
            start = json.loads((p / "control.jsonl").open().readline())[0]
            ref = np.array(json.loads((p / "layout.json").read_text())["ref"])[:, :2]
        a = a[a[:, 0] >= start - 1e-5, :3]
        a[:, 0] -= a[0, 0]
        if s == "Town03":
            end = a[:, 1] < -57
        elif s == "Town04-1":
            end = a[:, 2] >= 188.8
        else:
            end = (np.arange(len(a)) > a[:, 2].argmin()) & (a[:, 2] >= 161.6)
    a = a[: np.flatnonzero(end)[0] + 1]
    assert np.diff(a[:, 0]).min() > -1e-6 and len(a) > 50
    return a, dist(a[:, 1:3], ref), len(info["updates"])


def folder(i, s, assisted):
    return (
        runs
        / f"{i:02}"
        / (
            {
                "Town03": ["probe/Town03", "service/Town03"],
                "Town06": ["06-probe/Town06", "06-service/Town06"],
                "Town04-1": ["park", "assisted"],
                "Town04-2": ["junction"],
            }[s][assisted]
        )
    )


def pack():
    """Extract the measured segments with timestamps, reference errors and actual update counts."""
    records = {}
    for s in scenes:
        for i in range(1, 11):
            for b in range(1 if s == scenes[-1] else 2):
                a, err, u = track(folder(i, s, b), s)
                records[f"{i}_{s}_{b}"] = np.column_stack((a, err, np.full(len(a), u)))
    np.savez_compressed(root / "tracks.npz", **records)


def calculate(source):
    """Compare each drive with the other nine runs assigned cloud access in that scene."""
    archive = np.load(source / "tracks.npz", allow_pickle=False)
    n = 10
    data = {}
    out = []
    for s in scenes:
        count = 1 if s == "Town04-2" else 2
        for i in range(1, n + 1):
            for b in range(count):
                p = f"{i}_{s}_{b}"
                segment = archive[p]
                a, err, u = segment[:, :3], segment[:, 3], int(segment[0, 4])
                xy = a[:, 1:3]
                ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                ts = np.round(a[:, 0] * 100).astype(int)
                unique, idx = np.unique(ts[::-1], return_index=True)
                data[i, s, b] = (
                    xy,
                    unique,
                    xy[::-1][idx],
                    (np.r_[ds, 0] + np.r_[0, ds]) / (2 * ds.sum()),
                )
                out.append(
                    dict(
                        trial=i,
                        scene=s,
                        assisted=b,
                        updates=u,
                        Time_s=a[-1, 0],
                        Length_m=ds.sum(),
                        MeanCTE_m=err.mean(),
                        MaxCTE_m=err.max(),
                        ADE_cm="",
                        Gap_cm="",
                        source=str(p),
                    )
                )
    for r in out:
        i, s, b = r["trial"], r["scene"], r["assisted"]
        if s == scenes[-1]:
            continue
        x, t, y, w = data[i, s, b]
        ade = []
        gap = []
        for j in range(1, n + 1):
            if i == j:
                continue
            a, u, z, _ = data[j, s, 1]
            _, l, h = np.intersect1d(t, u, assume_unique=True, return_indices=True)
            assert len(l) > 0
            ade.append(np.linalg.norm(y[l] - z[h], axis=1).mean() * 100)
            gap.append(w @ dist(x, a) * 100)
        r.update(ADE_cm=mean(ade), Gap_cm=mean(gap))
    save("drives.csv", out)
    return out
