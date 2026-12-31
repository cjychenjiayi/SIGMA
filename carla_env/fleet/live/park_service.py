"""Validate the parked-row target on the moving car's own camera before contraction."""

import json, sys, time
from pathlib import Path
import numpy as np, cv2
from models import load, match, make_predictor
from policy import confirmed
from approach import remaining, LEAD_SECONDS, approach_speed
from park_camera import front_camera, project

p = Path(sys.argv[1])
edge = load("carla39", p)
image = np.zeros((720, 1080, 3), np.uint8)
edge(image)
predict = make_predictor(p)
predict(image, np.array([[500, 365, 540, 405]]))
(p / "ready").touch()
seen = set()
while not (p / "stop").exists():
    time.sleep(0.025)
    f = p / "control.jsonl"
    if not f.exists() or not f.stat().st_size:
        continue
    lines = f.read_text().splitlines()
    if not lines:
        continue
    t, x, y, h, *_ = json.loads(lines[-1])
    if t in seen:
        continue
    frames = list((p / "tmp/movie").glob("front-*.jpg"))
    if not frames:
        continue
    frame = min(frames, key=lambda a: abs(float(a.stem[6:]) - t))
    if abs(float(frame.stem[6:]) - t) > 0.055:
        continue
    movie = p / "tmp/movie"
    stamp = float(frame.stem[6:])

    # Match the exposure to its odometry rather than a delayed control sample.
    def lookup(name):
        for line in reversed((movie / name).read_text().splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if abs(row[0] - stamp) < 1e-5:
                return row

    pose = lookup("pose.jsonl")
    heading = lookup("heading.jsonl")
    if pose is None or heading is None:
        continue
    _, x, y, vx, vy = pose
    h = heading[1]
    im = cv2.imread(str(frame))
    if im is None:
        continue
    seen.add(t)
    start = time.monotonic()
    target = np.array(json.loads((p / "boxes.json").read_text()))[-1].mean(0)
    route = json.loads((p / "layout.json").read_text())["ref"]
    history = (movie / "pose.jsonl").read_text().splitlines()
    speed = approach_speed(
        [json.loads(line) for line in history if line.endswith("]")], pose[0], np.hypot(vx, vy)
    )
    eta = remaining(route, (x, y), target, speed)
    if not 0 < eta <= LEAD_SECONDS:
        continue
    front = front_camera(json.loads((p / "spawn.json").read_text()))
    pixel = project(target, (x, y, h), front)
    if pixel is None:
        continue
    det = edge(im)
    hit = match(det, pixel)
    if not hit or hit["goc"] < 0.5 or hit["msp"] >= 0.8:
        continue
    result, seg = predict(im, np.array([hit["box"]]))
    ok = confirmed(result["targets"][0], hit["box"])
    report = dict(
        stamp=pose[0],
        eta=eta,
        frame=frame.name,
        hit=hit,
        confirmed=bool(ok),
        seconds=time.monotonic() - start,
        **result
    )
    with (p / "requests.jsonl").open("a") as f:
        print(json.dumps(report), file=f)
    if ok:
        cv2.imwrite(str(p / "mask.png"), np.uint8(seg[0]) * 255)
        (p / "reply.tmp").write_text(json.dumps(report))
        (p / "reply.tmp").replace(p / "reply.json")
        break
