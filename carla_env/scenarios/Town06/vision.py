"""Detect on the central crop and return boxes in full camera coordinates."""

import sys
import json
import time
from pathlib import Path

import numpy as np

from models import load, match

io = Path(sys.argv[1])


def predict(d):
    """Translate crop detections back to image pixels before matching target projections."""
    t = time.monotonic()
    im = d["image"]
    x, y, h = d["pose"]
    offset = np.array([270, 180, 270, 180])
    edge_boxes = edge(im[180:540, 270:810])
    for box in edge_boxes:
        box["box"] = (np.asarray(box["box"]) + offset).tolist()
    targets = {}
    for i in d["ids"].tolist():
        # Project from a camera 2 m ahead of the ego origin. The principal point
        # is (540, 360) px and the projection uses a focal length of 540 px.
        dx, dy = d["raw"][i].mean(0) - [x, y]
        z = dx * np.cos(h) + dy * np.sin(h) - 2
        if z <= 0:
            continue
        xy = [540 + 540 * (dx * np.sin(h) - dy * np.cos(h)) / z, 360 + 540 * 1.6 / z]
        targets[i] = dict(pixel=xy, edge=match(edge_boxes, xy))
    # High objectness with low class confidence marks an unknown candidate.
    req = [
        i
        for i, r in targets.items()
        if r["edge"] and r["edge"]["msp"] < 0.8 and r["edge"]["goc"] >= 0.5
    ]
    # Reject ambiguous matches when two projected targets share a single detection.
    if len(req) > 1 and targets[req[0]]["edge"] is targets[req[1]]["edge"]:
        req = []
    return dict(seq=int(d["seq"]), targets=targets, ids=req, edge_s=time.monotonic() - t)


edge = load("carla39", io)
# Warm up the local detector on a blank crop before signaling readiness.
edge(np.zeros((360, 540, 3), dtype=np.uint8))
(io / "ready").touch()
while True:
    request = io / "request.npz"
    if not request.exists():
        time.sleep(0.008)
        continue
    request.replace(io / "current.npz")
    with np.load(io / "current.npz") as d:
        row = predict(d)
        seq = row["seq"]
        if any(v.get("edge") for v in row["targets"].values()):
            import cv2

            cv2.imwrite(str(io / f"{seq}.png"), d["image"])
        if row["ids"]:
            tracked = [d["raw"][k].mean(0).tolist() for k in row["ids"]]
            target = dict(
                seq=seq,
                stamp=float(d["stamp"]),
                xy=tracked,
                boxes=[row["targets"][k]["edge"]["box"] for k in row["ids"]],
            )
            (io / "aim.tmp").write_text(json.dumps(target))
            (io / "aim.tmp").replace(io / "aim.json")
            np.savez(io / f"{seq}.npz", **{k: d[k] for k in d.files if k != "image"})
    (io / "tmp.json").write_text(json.dumps(row))
    (io / "tmp.json").replace(io / "perception.json")
