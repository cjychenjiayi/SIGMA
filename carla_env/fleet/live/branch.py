"""Check one live recording before reusing it. Keep failed attempts on explicit resume."""

import json
from pathlib import Path
import sys


def check(directory, town, assisted):
    scene = directory / town if town else directory
    if not directory.exists():
        return "missing output"
    try:
        summary = json.loads((scene / "summary.json").read_text())
        if not summary["checkpoint_reached"]:
            return "missed endpoint"
        collisions = scene / "tmp/movie/collisions.jsonl"
        if summary["collisions"] or collisions.read_text().strip():
            return "collision"
        # Service assignment is fixed before the drive. Zero accepted updates
        # are an outcome of an assigned drive, not a reason to repeat it.
        updates = summary["updates"]
        if not isinstance(updates, list):
            return "invalid update log"
        if updates and not assisted:
            return "service applied on a local drive"
        if not (scene / "tmp/movie/pose.jsonl").stat().st_size:
            return "missing odometry"
    except (OSError, KeyError, ValueError, TypeError):
        return "incomplete recording"
    return "complete"


if __name__ == "__main__":
    folder, town, request, mode = sys.argv[1:]
    folder = Path(folder)
    result = check(folder, town, request == "service")
    if result == "missing output" and mode != "check":
        result = "new"
    if result not in ("complete", "new"):
        if mode != "resume":
            raise SystemExit(f"{folder}: {result}. Inspect the log before running resume.")
        # Keep the entire branch, including sensor logs, outside the scored runs.
        archive = folder.parents[2] / "attempts" / folder.parent.name
        archive.mkdir(parents=True, exist_ok=True)
        attempt = 1
        while (archive / f"{folder.name}.{attempt}").exists():
            attempt += 1
        target = archive / f"{folder.name}.{attempt}"
        folder.rename(target)
        print(f"Saved {result} in {target}", file=sys.stderr)
        result = "new"
    print(result)
