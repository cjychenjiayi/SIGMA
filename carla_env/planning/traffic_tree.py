"""Map-specific choices for the CARLA demo. Distances are in ROS metres."""

import os
import json
import time
import uuid
from pathlib import Path
import numpy as np

from policy import evaluate, confirmed


def consult(d, image, prompts, ids, turn_ref=None):
    """Wait in the planning worker while ROS continues executing the local trajectory."""
    q = Path(os.environ["JOBS"]) / uuid.uuid4().hex
    start = time.monotonic()
    np.savez(q.with_suffix(".npz"), image=image, boxes=prompts)
    q.with_suffix(".npz").replace(q.with_suffix(".request"))
    reply = q.with_suffix(".json")
    while not reply.exists():
        if time.monotonic() - start > 5:
            return dict(action="timeout", key=q.name)
        time.sleep(0.005)
    data = json.loads(reply.read_text())
    data.update(key=q.name, elapsed=time.monotonic() - start, action="unconfirmed")
    targets = data.get("targets", [])
    # The returned masks must correspond one-to-one with the requested targets.
    if not targets or len(targets) != len(ids) or len(prompts) != len(ids):
        return data
    raw = d["raw"]
    for k, t, p in zip(ids, targets, prompts):
        t["range_m"] = float(np.linalg.norm(raw[k].mean(0) - d["pose"][:2]))
        if not confirmed(t, p):
            return data
    ref = d["ref"] if turn_ref is None else turn_ref
    data.update(evaluate(d["local"], raw, ids, ref, turn_ref is not None))
    return data
