"""Attach the online planner to a fresh bridge run."""

import os
import sys
import time
import multiprocessing as mp
from pathlib import Path

path = Path(sys.argv[1])
town = sys.argv[2]
if town == "03":
    import intersection as run

    # Ten workers share the rollout jobs. The ready flag signals pool startup.
    with mp.Pool(10) as pool:
        (path / "planner_ready").touch()
        while not (path / "stop").exists():
            run.poll(pool, path)
            time.sleep(0.015)
else:
    from highway import engine

    # Town06 uses seed 78 for sampling, enables service and looks ahead.
    with engine(path / "online", 78, False, True) as serve:
        (path / "planner_ready").touch()
        while not (path / "stop").exists():
            serve()
            time.sleep(0.01)
