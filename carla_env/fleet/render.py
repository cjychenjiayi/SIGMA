"""Render the six measured trial-02 branches at 10 Hz on their own route clocks."""

from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import cv2
import imageio_ffmpeg as ff
import pandas as pd
from measure import root, data_root, scenes as names

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video"))
from overlay import lanes

camera = data_root / "cameras"
meta = dict(np.load(camera / "scene.npz"))
tracks = np.load(data_root / "tracks.npz")
methods = ["ocp", "sigma"]
orders = pd.read_csv(root / "orders.csv").query("slots==2 and window==3.5")
selected = {}
for m in methods:
    (pair,) = orders[orders.method == m.upper()].selected.unique()
    selected[m] = pair.split("+")


@lru_cache(None)
def drive(s, served):
    key = f"{s}_{int(served)}"
    a = tracks["2_" + key]
    return dict(
        a=a,
        ref=meta[key],
        duration=a[-1, 0],
        distance=np.linalg.norm(np.diff(a[:, 1:3], axis=0), axis=1).sum(),
        key=key,
    )


def camera_frame(d, t):
    # Each output consumes a stream in chronological order. Hold its last frame at the goal.
    if "frames" not in d:
        d["frames"] = ff.read_frames(str(camera / (d["key"] + ".mp4")), pix_fmt="bgr24")
        info = next(d["frames"])
        d["shape"] = (*info["size"][::-1], 3)
        d["index"] = -1
    target = round(10 * min(t, d["duration"]))
    while d["index"] < target:
        d["frame"] = np.frombuffer(next(d["frames"]), np.uint8).reshape(d["shape"])
        d["index"] += 1
    return d["frame"]


navy = (66, 44, 23)
muted = (135, 110, 85)
bg = (252, 248, 243)
white = (255, 255, 255)
colors = [(185, 96, 43), (112, 128, 0)]


def label(im, x, y, text, size=0.62, c=navy, w=1):
    cv2.putText(im, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, c, w, cv2.LINE_AA)


def rectangle(im, x, y, w, h, c):
    cv2.rectangle(im, (x, y), (x + w - 1, y + h - 1), c, -1)


def header(title, subtitle):
    im = np.full((900, 1600, 3), bg, np.uint8)
    label(im, 34, 49, "SIGMA", 1.18, colors[1], 3)
    label(im, 212, 48, title, 0.95, navy, 2)
    label(im, 36, 82, subtitle, 0.63, muted)
    return im


def birdview(d, t):
    im = np.full((218, 364, 3), bg, np.uint8)
    xy = d["a"][:, 1:3]
    center = (xy.min(0) + xy.max(0)) * 0.5
    scale = min(326 / max(np.ptp(xy[:, 0]), 1), 178 / max(np.ptp(xy[:, 1]), 1))

    def transform(p):
        return np.int32((p - center) * [scale, -scale] + [182, 109])

    ref = transform(d["ref"])
    cv2.polylines(im, [ref], False, (232, 224, 213), 14, cv2.LINE_AA)
    cv2.polylines(im, [ref], False, muted, 2, cv2.LINE_AA)
    part = transform(xy[d["a"][:, 0] <= d["a"][0, 0] + t])
    cv2.polylines(im, [part], False, colors[1], 4, cv2.LINE_AA)
    cv2.circle(im, tuple(part[-1]), 6, navy, -1, cv2.LINE_AA)
    return im


def panel(im, s, x, y, t):
    rectangle(im, x, y, 760, 369, white)
    label(im, x + 15, y + 31, s, 0.7, navy, 2)
    same = (s in selected["ocp"]) == (s in selected["sigma"])
    for j, m in enumerate(methods):
        yes = s in selected[m]
        d = drive(s, yes)
        u = x + 10 + 374 * j
        if same and j:
            image = birdview(d, t)
            title = "BEV   /   measured path"
            caption = "Gray: initial reference"
        else:
            image = cv2.resize(camera_frame(d, t), (364, 218), interpolation=cv2.INTER_AREA)
            title = ("OCP + SIGMA" if same else m.upper()) + (
                "   /   Cloud" if yes else "   /   Local"
            )
            caption = f"{min(t,d['duration']):.1f} s" + (
                "    Finished" if t >= d["duration"] else ""
            )
        im[y + 49 : y + 267, u : u + 364] = image
        label(im, u + 5, y + 301, title, 0.6, colors[j], 2)
        label(im, u + 5, y + 337, caption, 0.56, muted)
    label(
        im,
        x + 490,
        y + 31,
        "Shared execution" if same else "Different allocations",
        0.55,
        muted if same else colors[1],
        2,
    )


def comparison(im, s, x, y):
    """Plot measured routes with equal horizontal and vertical metre scales."""
    rectangle(im, x, y, 760, 369, white)
    label(im, x + 15, y + 31, s + "    /    measured trajectories", 0.69, navy, 2)
    highway = s == "Town06"
    # Map both frames to longitudinal/lateral coordinates for the straight segments.
    origin = np.array([166.0, -144.0]) if highway else np.array([412.0, 63.0])
    scale = 6.5 if highway else 13
    if s == "Town03":
        origin, scale = np.array([-19.0, 146.0]), 10

    def transform(xy):
        v = np.array(xy)[:, :2] - origin
        if s == "Town04-1":
            v = v[:, ::-1] * [1, -1]
        return np.int32([366, 102] + v * [scale, -scale])

    pane = np.full((208, 730, 3), bg, np.uint8)
    obs = meta["highway" if highway else "park"]
    for box in obs:
        cv2.fillConvexPoly(pane, transform(box), (165, 146, 124), cv2.LINE_AA)
    for j, m in enumerate(methods):
        d = drive(s, s in selected[m])
        if j == 0:
            cv2.polylines(pane, [transform(d["ref"])], False, (189, 174, 159), 2, cv2.LINE_AA)
        pts = transform(d["a"][:, 1:3])
        cv2.polylines(pane, [pts], False, colors[j], 5 if j == 0 else 2, cv2.LINE_AA)
        label(
            im,
            x + 16 + j * 366,
            y + 304,
            m.upper() + "    " + f"{d['duration']:.2f} s    {d['distance']:.2f} m",
            0.61,
            colors[j],
            2,
        )
    im[y + 52 : y + 260, x + 15 : x + 745] = pane
    label(
        im, x + 16, y + 343, "Local road segment   /   gray: reference and obstacles", 0.55, muted
    )


def comparison_frames():
    duration = max(drive(s, s in selected[m])["duration"] for s in names for m in methods)
    for n in range(round(duration * 10) + 1):
        t = n / 10
        im = header(
            "04   /   Trial 02    /    CARLA + ROS + RDA",
            f"Elapsed time  {t:05.1f} s       1x simulation time      /      full-route timing      /      completed routes shown in plan view",
        )
        for i, s in enumerate(names):
            x, y = 32 + 776 * (i % 2), 110 + 386 * (i // 2)
            if (
                s != "Town04-2"
                and (s in selected["ocp"]) != (s in selected["sigma"])
                and t > max(drive(s, s in selected[m])["duration"] for m in methods) + 0.5
            ):
                comparison(im, s, x, y)
            else:
                panel(im, s, x, y, t)
        yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB).tobytes()
    for _ in range(60):
        yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB).tobytes()
    drive.cache_clear()


@lru_cache(None)
def detail(key, masked):
    """Show the actual prompt or returned mask and a visual lane overlay."""
    im = meta[key + "image"].copy()
    mask = meta[key + "mask"].astype(np.uint8)
    boxes = meta[key + "boxes"].astype(int)
    h, w = mask.shape
    if masked:
        for x, y, u, v in lanes(im, mask, key.startswith("Town03")):
            # The lane overlay returns coordinates on its 1200 by 675 working image.
            x, y, u, v = np.rint(
                np.array([x, y, u, v]) * [w / 1200, h / 675, w / 1200, h / 675]
            ).astype(int)
            cv2.line(im, (x, y), (u, v), (35, 214, 255), 3, cv2.LINE_AA)
        im[mask > 0] = (140, 222, 8)
    else:
        for x, y, r, b in boxes:
            cv2.rectangle(im, (x - 2, y - 2), (r + 2, b + 2), (10, 212, 255), 3)
    # Center the inset on the union of the detected boxes. Preserve aspect ratio.
    cx, cy = (boxes[:, :2].min(0) + boxes[:, 2:].max(0)) // 2
    width = min(w, max(int(w * 0.36), int(1.6 * (boxes[:, 2].max() - boxes[:, 0].min()))))
    height = width * 3 // 5
    x = int(np.clip(cx - width // 2, 0, w - width))
    y = int(np.clip(cy - height // 2, 0, h - height))
    return cv2.resize(im[y : y + height, x : x + width], (420, 252))


def fast_slow():
    """Align independent drives at route start, preserving the logged update times."""
    events = ["Town030", "Town060", "Town061"]
    writer = ff.write_frames(
        str(root / "SIGMA-Fast-Slow.mp4"),
        (1600, 900),
        fps=10,
        codec="libx264",
        pix_fmt_in="bgr24",
        quality=None,
        macro_block_size=1,
        output_params=["-preset", "veryfast", "-crf", "17", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for n in range(201):
            t = n / 10
            im = header(
                "Fast and slow planning     /     SIGMA     /     Trial 02",
                f"{t:04.1f} s     /     1x simulation time     /     Separate CARLA drives aligned at route start",
            )
            label(im, 38, 139, "FAST    /    Local RDA control", 0.88, navy, 2)
            for i, s in enumerate(names):
                x = 36 + 386 * i
                d = drive(s, s in selected["sigma"])
                rectangle(im, x, 162, 370, 279, white)
                im[172:382, x + 10 : x + 360] = cv2.resize(camera_frame(d, t), (350, 210))
                label(im, x + 12, 419, s, 0.66, navy, 2)
                applied = sum(t + 1e-5 >= meta[k + "clock"][-1] for k in events if k.startswith(s))
                status = (
                    "Finished"
                    if t >= d["duration"]
                    else f"Updated  {applied}" if applied else "Local"
                )
                label(im, x + 197, 419, status, 0.62, colors[1] if applied else muted, 2)
            label(im, 38, 500, "SLOW    /    Cloud assistance", 0.88, navy, 2)
            rectangle(im, 36, 525, 1528, 340, white)
            active = [k for k in events if meta[k + "clock"][0] <= t + 1e-5]
            if not active:
                label(im, 77, 644, "Town03 and Town06 have cloud slots.", 0.98, colors[1], 2)
                label(
                    im,
                    77,
                    726,
                    "Local control continues while the vehicles approach the obstacles.",
                    0.8,
                    muted,
                )
            else:
                k = active[-1]
                stamp, request, reply, apply = meta[k + "clock"]
                label(im, 58, 569, "Local unknown detection", 0.7, navy, 2)
                label(im, 504, 569, "SAM mask and lane overlay", 0.7, navy, 2)
                im[592:844, 58:478] = detail(k, False)
                if t + 1e-5 >= reply:
                    im[592:844, 504:924] = detail(k, True)
                else:
                    rectangle(im, 504, 592, 420, 252, bg)
                    label(im, 598, 720, "Awaiting result", 0.74, muted)
                label(im, 976, 575, k[:6] + "   /   Update " + str(int(k[-1]) + 1), 0.82, navy, 2)
                for i, (at, title) in enumerate(
                    zip(
                        [stamp, request, reply, apply],
                        ["Observation", "Cloud request", "Cloud response", "Control update"],
                    )
                ):
                    col = colors[1] if t + 1e-5 >= at else muted
                    label(im, 978, 633 + 43 * i, title, 0.69, col, 2)
                    label(
                        im,
                        1386,
                        633 + 43 * i,
                        f"{at:.2f} s" if t + 1e-5 >= at else "...",
                        0.69,
                        col,
                        2,
                    )
                action = {"right": "Pass on the right", "follow_turn": "Follow the turn"}[
                    str(meta[k + "action"])
                ]
                label(
                    im,
                    978,
                    828,
                    "Decision tree    /    " + (action if t + 1e-5 >= reply else "Pending"),
                    0.69,
                    navy,
                    2,
                )
            writer.send(im)
            if n == 100:
                cv2.imwrite(str(root / "fast-slow.png"), im)
    finally:
        writer.close()
