"""Persistent simulation service. Inputs are current images and local detections."""

from pathlib import Path
import os
import time
import json
import sys
import cv2
import traceback
import numpy as np

queue = Path(os.environ["JOBS"])
from models import make_predictor

predict = make_predictor(queue)
# Warm up UnSniffer and SAM once on black BGR images before accepting requests.
# Each row is a dummy SAM prompt [left, top, right, bottom] in pixels.
# The coordinates are arbitrary. Both predictions are discarded.
predict(
    # Town06 front camera: height, width, channels.
    np.zeros((720, 1080, 3), np.uint8),
    np.array([[100, 200, 145, 260], [210, 220, 310, 270]]),
)
predict(
    # Town03 oblique crop: height, width, channels.
    np.zeros((360, 640, 3), np.uint8),
    np.array([[100, 120, 160, 180], [210, 120, 260, 180]]),
)
# The launcher waits for this signal so the first request skips model startup.
(queue / "ready").touch()
while not (queue / "stop").exists():
    for job in queue.glob("*.request"):
        key = job.with_suffix("")
        try:
            with np.load(job) as d:
                # Live requests pair the captured image with local UnSniffer detections.
                result, seg = predict(d["image"], d["boxes"])
            np.savez_compressed(str(key) + "-mask.npz", masks=seg)
        except Exception:
            result = dict(error=traceback.format_exc())
        job.rename(key.with_suffix(".input"))
        # Rename the complete response so the planner never reads partial JSON.
        key.with_suffix(".tmp").write_text(json.dumps(result))
        key.with_suffix(".tmp").replace(key.with_suffix(".json"))
        print(key.name, result, flush=True)
    # Poll every 5 ms in wall time, independently of the simulator clock.
    time.sleep(0.005)
