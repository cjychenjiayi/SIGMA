"""Monitor the drive using vehicle odometry, independently of service decisions."""

import json
import sys
import time
from pathlib import Path

run = Path(sys.argv[1])
turn = run.name == "Town03"
movie = run / "tmp/movie"
pose = movie / "pose.jsonl"


def rows(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


# The 95 s wall-clock timeout guards against a stalled run.
# Odometry determines when the vehicle reaches its checkpoint.
end = time.monotonic() + 95
while time.monotonic() < end:
    track = rows(pose)
    if track:
        stamp, x, y, vx, vy = track[-1]
        if (turn and x <= -67 and abs(y - 143.7) < 3 and vx * vx + vy * vy < 0.04) or (
            not turn and x >= 220
        ):
            break
    time.sleep(0.1)
else:
    raise SystemExit("Route checkpoint not reached. Inspect " + str(run / "logs"))
events = rows(run / ("tmp/actions.jsonl" if turn else "online/controller.jsonl"))
updates = [e["seq"] for e in events if e.get("active") or e.get("event") == "apply"]
collision = movie / "collisions.jsonl"
if not collision.exists():
    raise RuntimeError("No collision listener log")
summary = dict(
    town=run.name,
    checkpoint_reached=True,
    final_xy=[x, y],
    updates=updates,
    collisions=rows(collision),
)
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary, flush=True)
