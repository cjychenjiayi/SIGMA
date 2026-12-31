"""Match separate local detections to the two projected Town03 targets."""

import sys
import json
import time
from pathlib import Path

import numpy as np

from models import load, overlap

io = Path(sys.argv[1])
model = load("carla39", io)
# Warm up the local detector on a blank crop before signaling readiness.
model(np.zeros((360, 640, 3), dtype=np.uint8))
(io / "ready").touch()
while True:
    req = io / "request.npz"
    if not req.exists():
        time.sleep(0.01)
        continue
    (io / "busy").touch()
    with np.load(req) as d:
        seq = int(d["seq"])
        started = time.monotonic()
        det = model(d["image"])
        # Require objectness >= 0.5, class confidence < 0.8 and IoU >= 0.5
        # with each projected target. Keep the best overlap per target.
        hits = []
        for b in d["projected"]:
            valid = [
                v for v in det if v["goc"] >= 0.5 and v["msp"] < 0.8 and overlap(v["box"], b) >= 0.5
            ]
            hits.append(max(valid, key=lambda v: overlap(v["box"], b), default=None))
        # One detection cannot stand in for both the truck and the doghouse.
        if all(hits) and hits[0] is hits[1]:
            hits = [None, None]
        if all(hits):
            target = dict(
                seq=seq,
                stamp=float(d["stamp"]),
                xy=d["raw"].mean(1).tolist(),
                boxes=[h["box"] for h in hits],
            )
            (io / "aim.tmp").write_text(json.dumps(target))
            (io / "aim.tmp").replace(io / "aim.json")
        out = dict(
            request_wall=float(d["request_wall"]),
            edge_s=time.monotonic() - started,
            seq=seq,
            hits=hits,
            stamp=float(d["stamp"]),
            pose=d["pose"].tolist(),
            speed=float(d["speed"]),
        )
    req.replace(io / f"{seq}.npz")
    (io / "match.tmp").write_text(json.dumps(out))
    (io / "match.tmp").replace(io / "match.json")
