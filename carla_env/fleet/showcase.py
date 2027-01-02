"""Render the project-page comparison and split an optional online demo by its frame log."""

import json
from pathlib import Path
import subprocess
import sys

import cv2
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render import camera_frame, drive, methods, names, root, selected

media = Path(__file__).resolve().parents[2] / "planning/media"
teal, navy, rust = "#007868", "#102d43", "#b9511e"


def text(canvas, xy, value, size, color=navy, bold=False):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    ImageDraw.Draw(canvas).text(xy, value, font=font, fill=color, anchor="lm")


def layout():
    canvas = Image.new("RGB", (1600, 900), "#f4f8fa")
    for j, policy in enumerate(methods):
        x = 25 + j * 800
        text(canvas, (x, 37), policy.upper(), 33, (rust, teal)[j], True)
        text(canvas, (x + 155, 37), " + ".join(selected[policy]), 26)
    text(
        canvas, (27, 873), "Trial 02     /     Paired CARLA drives aligned at spawn", 22
    )
    text(canvas, (825, 873), "Gray   Reference      Teal   Driven path", 21)
    return canvas


def routes():
    # Use one coordinate transform per route for both sides of the comparison.
    base = layout()
    paths = []
    for i, scene in enumerate(names):
        pair = [drive(scene, scene in selected[m]) for m in methods]
        points = np.vstack([d["a"][:, 1:3] for d in pair])
        scale = min(
            360 / max(1, np.ptp(points[:, 0])), 124 / max(1, np.ptp(points[:, 1]))
        )
        center = (points.max(0) + points.min(0)) / 2
        for j, d in enumerate(pair):
            x, y = 24 + 800 * j, 69 + 195 * i
            cloud = scene in selected[methods[j]]
            ImageDraw.Draw(base).rectangle((x, y, x + 751, y + 186), fill="white")
            text(base, (x + 341, y + 24), scene, 22, navy, True)
            text(
                base,
                (x + 480, y + 24),
                "Cloud" if cloud else "Local",
                21,
                teal if cloud else rust,
            )
            ref, xy = [
                np.int32((p - center) * [scale, -scale] + [x + 535, y + 115])
                for p in (d["ref"], d["a"][:, 1:3])
            ]
            paths.append((d, x, y, ref, xy))
    base = np.array(base)
    for d, x, y, ref, _ in paths:
        # Clip the reference at the panel edge when the route extends past the goal.
        roi = base[y + 45 : y + 184, x + 335 : x + 747]
        cv2.polylines(
            roi,
            [ref - np.int32([x + 335, y + 45])],
            False,
            (172, 185, 195),
            5,
            cv2.LINE_AA,
        )
    duration = max(d["duration"] for d, *_ in paths)
    for frame in range(int(np.ceil(duration * 5)) + 1):
        t = frame / 5  # Ten video frames per second, two seconds of driving.
        im = base.copy()
        for d, x, y, _, xy in paths:
            frame_bgr = camera_frame(d, t)
            im[y + 3 : y + 183, x : x + 320] = cv2.resize(frame_bgr, (320, 180))[
                :, :, ::-1
            ]
            n = np.searchsorted(
                d["a"][:, 0], min(t, d["duration"]) + 1e-5, side="right"
            )
            cv2.polylines(im, [xy[:n]], False, (0, 126, 112), 3, cv2.LINE_AA)
            cv2.circle(im, tuple(xy[max(n - 1, 0)]), 6, (16, 45, 67), -1, cv2.LINE_AA)
            stamp = f"{min(t,d['duration']):.1f} s" + (
                "  End" if t >= d["duration"] else ""
            )
            cv2.putText(
                im,
                stamp,
                (x + 602, y + 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (36, 65, 87),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            im,
            "2x playback",
            (1380, 881),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.77,
            (0, 120, 104),
            2,
            cv2.LINE_AA,
        )
        yield Image.fromarray(im)


def comparison():
    writer = ff.write_frames(
        str(root / "SIGMA-Overview.mp4"),
        (1600, 900),
        fps=10,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=["-threads", "3", "-crf", "17", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        canvas = Image.new("RGB", (1600, 900), "white")
        panel = Image.open(media / "SIGMA-Fleet-Light.png").convert("RGB")
        panel.thumbnail((1530, 715), Image.Resampling.LANCZOS)
        canvas.paste(panel, ((1600 - panel.width) // 2, 95))
        text(
            canvas,
            (45, 48),
            "SIGMA     /     Four vehicles, two cloud slots, 4 s evaluation window",
            35,
            teal,
            True,
        )
        text(
            canvas,
            (45, 843),
            "Both serve Town03. OCP selects Town04-1 next. SIGMA selects Town06 to avoid a detour.",
            27,
        )
        for _ in range(100):
            writer.send(canvas.tobytes())
        for i, im in enumerate(routes()):
            if i == 56:
                im.save(root / "Overview.jpg", quality=94)
            writer.send(im.tobytes())
        result = Image.open(root / "results.png").convert("RGB")
        for _ in range(100):
            writer.send(result.tobytes())
    finally:
        writer.close()


def split(folder):
    # Each clock row maps a recorded 10 Hz sample to its first video timestamp.
    rows = json.loads((folder / "decision-clock.json").read_text())
    for town in ("Town06", "Town03"):
        times = [r[2] for r in rows if r[0] == town]
        assert np.allclose(np.diff(times), 0.1)
        subprocess.run(
            [
                ff.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-ss",
                str(times[0]),
                "-i",
                str(folder / "SIGMA-Decision.mp4"),
                "-t",
                str(len(times) / 10),
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(root / f"{town}.mp4"),
            ],
            check=True,
        )


if __name__ == "__main__":
    comparison()
    if len(sys.argv) == 2:
        split(Path(sys.argv[1]))
