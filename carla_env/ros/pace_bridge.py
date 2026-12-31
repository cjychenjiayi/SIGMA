#!/usr/bin/env python3
"""Optional wall-clock tick pacing around the original synchronous bridge.

The demo keeps a 0.1 s simulation step and the bridge never waits for vehicle control.
The original source is read, not edited. No catch-up bursts after a slow frame.
"""

import os
import sys
import time
from pathlib import Path

hz = float(os.environ["CARLA_BRIDGE_WALL_HZ"])
original = Path(sys.argv[1])
sys.argv = sys.argv[1:]
if not 0 < hz <= 60:
    raise ValueError("wall tick Hz must be in (0,60]")


def pace(bridge):
    now = time.monotonic()
    deadline = getattr(bridge, "_reference_next_wall_tick", now)
    if deadline > now:
        time.sleep(deadline - now)
    bridge._reference_next_wall_tick = max(deadline, time.monotonic()) + 1 / hz


source = original.read_text()
needle = "            frame = self.carla_world.tick()"
if source.count(needle) != 1:
    raise RuntimeError("Expected one synchronous bridge tick site")
source = source.replace(needle, "            _reference_wall_pace(self)\n" + needle)
print("Continuous bridge pacing:", hz, "wall ticks/s; fixed simulation step unchanged", flush=True)
namespace = {"__name__": "__main__", "__file__": str(original), "_reference_wall_pace": pace}
exec(compile(source, str(original), "exec"), namespace)
