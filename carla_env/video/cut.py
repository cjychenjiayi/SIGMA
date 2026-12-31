"""Read time-aligned camera streams and draw obstacle and route geometry."""

from pathlib import Path
import numpy as np
import cv2
import os
import re
import json
import subprocess
import sys
import math
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
from imageio_ffmpeg import get_ffmpeg_exe

# film.py creates a new canvas and drawing context for each video frame.
page = None
draw = None

R = Path(sys.argv[1]).resolve()


def lines(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def root(t):
    return R / ("Town" + t)


navy = "#112e46"
muted = "#516779"
bg = "#f2f6f8"
teal = "#007e73"
gold = "#bb5019"
blue = "#275abb"
white = "#ffffff"


@lru_cache(None)
def font(sz, b):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if b else "") + ".ttf",
        sz,
    )


def txt(x, y, s, sz=23, c=navy, b=False, a="lm"):
    draw.text((x, y), s, font=font(sz, b), fill=c, anchor=a)


def box(x, y, w, h, c=white, r=12):
    draw.rounded_rectangle((x, y, x + w, y + h), radius=r, fill=c)


def loadcams(d, key):
    return sorted((float(p.stem.split("-")[1]), p) for p in d.glob(key + "-*.jpg"))


# Choose the nearest recorded frame by simulation timestamp.
def near(rows, u):
    return min(rows, key=lambda a: abs(a[0] - u))[1]


def bytime(rows, u):
    """Return the last available state at the selected simulation time."""
    return next((v for t, v in reversed(rows) if t <= u + 0.001), rows[0][1])


def actions(t):
    d = root(t)
    if t == "06":
        io = d / "online"
        act = [
            a
            for a in lines(io / "controller.jsonl")
            if a["event"] in ("apply", "insufficient_lead")
        ]
        for a in act:
            r = next(r for r in lines(io / "decisions.jsonl") if r["seq"] == a["seq"])
            a.update(
                stamp=float(np.load(io / f"{a['seq']}.npz")["stamp"]),
                tree=r["tree"],
                ids=r["ids"],
                gain=r["gain"],
            )
            a["age"] = a["sim"] - a["stamp"]
    else:
        act = [a for a in lines(d / "tmp/actions.jsonl") if a["active"]]
        for a in act:
            a.update(sim=a["stamp"] + a["age"], ids=[0, 1], event="apply")
    return act


ink = "#425775"
coral = "#da6128"
amber = "#f9cfad"
mint = "#93dbcc"


def setup(t):
    global st, io, raw, env, route, pose, events, front, chase, zoom, kind
    st = t == "06"
    io = root(t) / "tmp/movie"
    pose = np.array(lines(io / "pose.jsonl"))
    env = lines(io / ("real_obstacles.jsonl" if st else "rda_obstacles.jsonl"))
    raw = lines(io / ("rda_obstacles.jsonl" if st else "actors.jsonl"))
    route = lines(io / "route.jsonl")
    events = actions(t)
    front = loadcams(io, "front")
    chase = loadcams(io, "view")
    zoom = lines(io / "zoom.jsonl") if (io / "zoom.jsonl").exists() else []
    kind = "Town" + t


def objects(u):
    e = np.array(bytime(env, u))
    if st:
        return np.array(bytime(raw, u))[:11], e[:11]
    act = near([row for row in raw if len(row[1]) == 5], u)
    b = np.array([a[1] for a in act])
    selected = b[np.linalg.norm(e[:3].mean(1)[:, None] - b.mean(1), axis=2).argmin(1)]
    # Align CARLA footprint sizes to the centers of the published ROS boxes.
    return selected + (e[:3].mean(1) - selected.mean(1))[:, None, :], e[:3]


def xyego(u):
    return pose[np.argmin(abs(pose[:, 0] - u)), 1:3]


def path(u):
    if not st:
        return np.array(route[0][1])
    return np.array(bytime(route, u))


# Project map coordinates into the overhead panel for display only.
def chart(x, y, w, h, u, center, scale, mark=(), previous=None, ego=True):
    img = Image.new("RGB", (2 * w, 2 * h), white)
    d = ImageDraw.Draw(img)

    def pr(points):
        return (np.asarray(points) - center) * [scale * 2, -scale * 2] + [w, h]

    def poly(pts, color, edge, width=2):
        d.polygon(list(map(tuple, pr(pts))), fill=color, outline=edge, width=width)

    def seg(pts, c, l):
        if len(pts) > 1:
            d.line(list(map(tuple, pr(pts))), fill=c, width=l, joint="curve")

    if not st:
        for wall in bytime(env, u)[3:]:
            poly(wall, "#f1f4f7", "#c2d0dd", 2)
        for label, body in near(raw, u):
            if label == "vehicle.tesla.model3":
                poly(body, "#aab9c5", "#8899a9", 2)
    if st:
        for shift in (-8.75, -5.25, -1.75, 1.75, 5.25, 8.75):
            for a in range(85, 235, 5):
                seg([[a, -143.5 + shift], [a + 2.8, -143.5 + shift]], "#d3dde5", 3)
    if previous is not None:
        seg(path(previous), "#bec8d4", 5)
    seg(path(u), blue, 5)
    bodies, pads = objects(u)
    for k, (b, e) in enumerate(zip(bodies, pads)):
        selected = k in mark
        poly(e, amber if not selected else "#ffbf8c", coral, 5 if selected else 3)
        poly(b, ink, navy, 2)
    if ego:
        pts = pose[pose[:, 0] <= u + 0.001, 1:3]
        seg(pts, teal, 9)
        if len(pts):
            v = pts[-1] - pts[max(0, len(pts) - 5)]
            yaw = (
                math.atan2(v[1], v[0]) if np.linalg.norm(v) > 0.001 else (0 if st else -math.pi / 2)
            )
            c, s = math.cos(yaw), math.sin(yaw)
            poly(
                np.array(
                    [
                        [-2.43, -1.08],
                        [1.4, -1.08],
                        [2.43, 0],
                        [1.4, 1.08],
                        [-2.43, 1.08],
                    ]
                )
                @ np.array([[c, s], [-s, c]])
                + pts[-1],
                teal,
                white,
                3,
            )
    page.paste(img.resize((w, h), Image.Resampling.LANCZOS), (x, y))


def dimensions(poly):
    sides = np.linalg.norm(poly - np.roll(poly, 1, axis=0), axis=1)[:2]
    return " × ".join("%.2f" % x for x in sorted(sides, reverse=True)) + " m"
