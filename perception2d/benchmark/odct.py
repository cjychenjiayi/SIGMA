"""Fit ODCT on validation detections and report held-out screening performance."""
from pathlib import Path

import numpy as np


def fit(scores, unknown):
    """Maximize P(score < t | OOD) + P(score > t | ID), breaking ties toward smaller t."""
    values = np.unique(scores)
    midpoints = values[:-1] + np.diff(values) / 2
    thresholds = np.unique(np.r_[0., values, midpoints, 1.])
    ood, known = np.sort(scores[unknown]), np.sort(scores[~unknown])
    if not len(ood) or not len(known):
        raise ValueError("Validation requires both known and unknown objects")
    hits = np.searchsorted(ood, thresholds, side="left")
    retained = len(known) - np.searchsorted(known, thresholds, side="right")
    objective = hits * len(known) + retained * len(ood)
    return thresholds[objective.argmax()]


def evaluate(data):
    if np.intersect1d(data["val_image"], data["test_image"]).size:
        raise ValueError("Validation and test images overlap")
    threshold = fit(data["val_confidence"], data["val_ood"])
    print(f"Validation threshold {threshold:.4f}")
    target = data["test_ood"]
    for name, flagged in [("UnSniffer", data["flagged"]), ("ODCT", data["test_confidence"] < threshold)]:
        recall = flagged[target].mean()
        retention = (~flagged[~target]).mean()
        g = recall + retention
        print(f"{name:10} OOD recall {recall:.2%} | ID retention {retention:.2%} | "
              f"G {g:.4f} | balanced accuracy {g/2:.2%}")


if __name__ == "__main__":
    with np.load(Path(__file__).with_name("matched.npz")) as data:
        evaluate(data)
