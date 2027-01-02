"""Assemble fixed-observation results and the recorded second CARLA trial."""

from pathlib import Path
import imageio_ffmpeg as ff
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from measure import root, data_root

size = (1600, 900)
ink = "#122e47"
green = "#00796d"
blue = "#285c9a"
media = Path(__file__).resolve().parents[2] / "planning/media"


def label(x, y, text, sz=29, color=ink, strong=False):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf" if strong else "DejaVuSans.ttf", sz)
    draw.text((x, y), str(text), font=font, fill=color, anchor="lm")


def slide(number, title):
    global im, draw
    im = Image.new("RGB", size, "#f3f7fb")
    draw = ImageDraw.Draw(im)
    label(55, 54, "SIGMA", 36, green, True)
    label(240, 54, f"{number:02}    /    {title}", 32, ink, True)


def table(head, rows, xs, y, dy):
    for x, h in zip(xs, head):
        label(x, y, h, 24, blue, True)
    for i, row in enumerate(rows):
        cy = y + (i + 1) * dy
        active = row[0] == "SIGMA"
        draw.rounded_rectangle(
            (50, cy - dy * 0.44, 1550, cy + dy * 0.44), 10, "#d5f1e9" if active else "white"
        )
        for x, v in zip(xs, row):
            label(x, cy, v, 27, green if active else ink, active)


def hold(seconds):
    frame = im.tobytes()
    for _ in range(seconds * 10):
        writer.send(frame)


def read(name):
    return pd.read_csv(root / (name + ".csv"), index_col=0)


writer = ff.write_frames(
    str(root / "SIGMA.mp4"),
    size,
    fps=10,
    codec="libx264",
    quality=None,
    macro_block_size=1,
    output_params=["-preset", "veryfast", "-crf", "17", "-movflags", "+faststart"],
)
writer.send(None)
try:
    slide(1, "Four vehicles    /    Two cloud slots    /    Fixed observations")
    panel = Image.open(media / "SIGMA-Fleet-Light.png")
    panel.thumbnail((1480, 705), Image.Resampling.LANCZOS)
    im.paste(panel, ((1600 - panel.width) // 2, 100))
    label(
        60,
        849,
        "Blue    Cloud assistance                 Yellow    Local planning                 Red    Reference path",
        27,
    )
    hold(8)
    slide(2, "Planning gain    /    4 s evaluation window")
    a = read("VIIa")
    table(
        ["Vehicle", "OCP", "SIGMA", "Real"],
        [[s, f"{v.ocp:.2f}%", f"{v.sigma:.2f}%", f"{v.real:.2f}%"] for s, v in a.iterrows()],
        [95, 560, 945, 1310],
        175,
        98,
    )
    label(85, 690, "OCP weights possible corrections by semantic confidence.", 31, blue, True)
    label(85, 765, "SIGMA samples obstacle geometry and measures the change in tracking cost.")
    label(85, 819, "Real measures the gain from replanning with ground-truth boxes.")
    hold(7)
    slide(3, "Which vehicle receives the second slot?")
    orders = pd.read_csv(root / "orders.csv").query("slots==2 and window==4.0")
    rows = []
    for method in ("OCP", "SIGMA"):
        (pair,) = orders[orders.method == method].selected.unique()
        rows.append([method, *pair.split("+")])
    table(["Policy", "Slot 1", "Slot 2"], rows, [100, 640, 1140], 200, 114)
    label(
        86,
        570,
        "Town06    /    Cloud assistance avoids a detour around the barrier and cone.",
        31,
        green,
        True,
    )
    label(86, 670, "Town04-1    /    Correcting the planter changes the path only slightly.", 30)
    label(86, 800, "Next    /    Paired CARLA drives from trial 02, aligned at spawn.", 28, blue)
    hold(6)
    from render import comparison_frames, fast_slow

    frames = comparison_frames()
    for i, frame in enumerate(frames):
        writer.send(frame)
        if i == 530:
            Image.frombytes("RGB", size, frame).save(root / "Drive-Light.png")
    slide(5, "Full-route results    /    Two slots, 4 s    /    Ten paired trials")
    t = read("VIII")
    table(
        ["Method", "ADE (cm)", "Gap (cm)", "Fleet distance (m)", "Mean time (s)"],
        [
            [m, f"{v.ADE_cm:.1f}", f"{v.Gap_cm:.1f}", f"{v.fleet_m:.2f}", f"{v.Time_s:.2f}"]
            for m, v in t.iterrows()
        ],
        [80, 490, 750, 990, 1290],
        150,
        76,
    )
    label(70, 769, "ADE, Gap and mean time cover Town03, Town06 and Town04-1.", 28)
    label(70, 822, "Fleet distance sums all four routes per trial, averaged over ten trials.", 28)
    im.save(root / "results.png")
    hold(10)
finally:
    writer.close()
fast_slow()
