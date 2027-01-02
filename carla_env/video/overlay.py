"""Extract lane markings for the video overlay from a single camera frame."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parent
r = out.parents[1]


def lanes(im, mask, turn):
    """Find visible road markings for display without changing the mapped reference."""
    scale = 1200 / im.shape[1]
    a = cv2.resize(im, (1200, 675), interpolation=cv2.INTER_AREA)
    fg = cv2.resize(mask.astype("uint8"), (1200, 675), interpolation=cv2.INTER_NEAREST)
    # Subtract the local background to highlight bright paint on darker pavement.
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    residual = g.astype("float32") - cv2.GaussianBlur(g, (0, 0), 9)
    raw = np.uint8(
        (residual > (12 if turn else 19))
        & (g > 125)
        & (np.ptp(a, axis=2) < 55)
        & (cv2.dilate(fg, np.ones((15, 15), np.uint8)) == 0)
    )
    if turn:
        top = cv2.morphologyEx(
            g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        )
        raw = raw * (top > 19)
    raw[: 320 if turn else 336] = 0
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    n, ids, stats, cs = cv2.connectedComponentsWithStats(raw)
    lines = []
    for k in range(1, n):
        x, y, w, h, num = stats[k]
        if num < 22 or max(w, h) < 13:
            continue
        segment = np.uint8(ids == k)
        points = np.argwhere(segment)[:, ::-1].astype("float32")
        _, (s, l), _ = cv2.minAreaRect(points)
        if max(l, s) < 1.6 * min(l, s):
            continue
        hits = cv2.HoughLinesP(segment, 1, np.pi / 180, threshold=9, minLineLength=12, maxLineGap=6)
        if hits is None or hits.size == 0:
            continue
        # OpenCV returns either (N, 1, 4) or (N, 4) line segments.
        p, q, u, v = max(hits.reshape(-1, 4), key=lambda z: np.linalg.norm(z[:2] - z[2:]))
        slope = (v - q) / (u - p + 0.0001)
        if turn:
            if not (-0.45 < slope < -0.08 and abs(u - p) > 34):
                continue
        elif not 0.38 < abs(slope) < 1.35 or (slope > 0 and x < 450) or (slope < 0 and x > 480):
            continue
        lines.append([int(m) for m in [p, q, u, v]])
    return lines
