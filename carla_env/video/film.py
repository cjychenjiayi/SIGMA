"""Render one timeline from synchronized CARLA frames and service records."""

import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()

import cut as c
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from cut import box, txt, navy, teal, blue, muted, gold, white, near, xyego
import subprocess
import cv2
import json
from functools import lru_cache


def clock(p):
    return p.stat().st_mtime


def distance(a, u):
    pts = c.pose[(c.pose[:, 0] >= a["stamp"] - 0.001) & (c.pose[:, 0] <= u + 0.001), 1:3]
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


# Collect the recorded observations and service outputs before rendering.
def prepare(t):
    """Map service wall times onto the simulator clock recorded during the drive."""
    c.second = False
    c.setup(t)
    q = c.root(t) / "service"
    r = c.root(t)
    rows = c.lines(r / "online/decisions.jsonl" if c.st else r / "decisions.jsonl")

    sim, wall = np.asarray(c.lines(c.io / "clock.jsonl")).T
    c.events = [v for v in c.events if v["event"] == "apply"]
    for a in c.events:
        key = a["tree"]["key"]
        d = next(v for v in rows if v["seq"] == a["seq"])
        a["det"] = d
        if c.st:
            start = next(
                e["wall"]
                for e in c.lines(r / "online/controller.jsonl")
                if e["event"] == "frame" and e["seq"] == a["seq"]
            )
        else:
            start = a.get("request_wall", clock(r / "tmp" / f"{a['seq']}.npz"))
        a["latency"] = a["wall"] - start
        time = clock(q / (key + ".input"))
        a["request"] = float(np.interp(time, wall, sim))
        a["sam"] = float(np.interp(time + a["tree"]["cloud_s"], wall, sim))
        a["reply"] = float(np.interp(clock(q / (key + ".json")), wall, sim))
        a["distance"] = distance(a, a["sim"])
        print(
            t,
            a["seq"],
            [round(a[k], 3) for k in ("stamp", "request", "sam", "reply", "sim", "distance")],
            flush=True,
        )
        with np.load(q / (key + ".input")) as z:
            im = z["image"][:, :, ::-1].copy()
            a["raw"] = Image.fromarray(im)
            a["edge"] = a["raw"].copy()
            g = ImageDraw.Draw(a["edge"])
            a["prompts"] = z["boxes"]
            for b in z["boxes"]:
                g.rectangle(tuple(b), outline="#ffdf57", width=3)
        masks = np.load(q / (key + "-mask.npz"))["masks"]
        from overlay import lanes

        seg = masks.any(axis=0)
        if c.st:
            im, seg = im[56:664], seg[56:664]
        vis = cv2.resize(im, (1200, 675))
        result = lanes(vis, cv2.resize(seg.astype("uint8"), (1200, 675)), not c.st)
        for x, y, v, w in result:
            cv2.line(vis, (x, y), (v, w), (255, 220, 14), 6, cv2.LINE_AA)
        m = cv2.resize(seg.astype("uint8"), (1200, 675), interpolation=cv2.INTER_NEAREST)
        vis[m > 0] = [10, 230, 160]
        cv2.drawContours(
            vis,
            cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            -1,
            (80, 255, 185),
            5,
        )
        a["mask"] = Image.fromarray(vis[191:533, 240:960] if c.st else vis)
        if a in c.events[:2]:
            a["labelled"] = unknown(a)
        a["zoom"] = [
            (z["exposure"], c.io / z["file"])
            for z in c.zoom
            if z["seq"] == a["seq"] and z["exposure"] <= a["sim"] + 0.001
        ]


from PIL import ImageFont
from functools import lru_cache

cyan = "#60e0cb"
pale = "#b7cfe1"
dark = "#0c253b"
soft = "#e9f1f7"
saffron = "#ffb271"


def tile(x, y, w, h, p):
    im = Image.open(p) if isinstance(p, Path) else p
    c.page.paste(ImageOps.fit(im, (w, h), method=Image.Resampling.BILINEAR), (x, y))


def label(x, y, s):
    box(x, y, int(c.font(16, True).getlength(s)) + 26, 32, navy, 6)
    txt(x + 13, y + 16, s, 16, white, True)


def bar(x, y, w, rate, color):
    box(x, y, w, 6, "#36546a", 3)
    if rate > 0:
        box(x, y, max(4, int(w * rate)), 6, color, 3)


def card(x, title, im, subtitle):
    box(x, 590, 448, 286, white, 8)
    txt(x + 14, 615, title, 19, navy, True)
    tile(x + 11, 637, 426, 190, im)
    txt(x + 14, 851, subtitle, 17, muted)


@lru_cache(60)
def read(p):
    return Image.open(p).convert("RGB")


def unknown(a):
    # Annotate detector boxes in original image coordinates before display.
    original = a["raw"]
    w, h = original.size
    view = ImageOps.fit(original, (1280, 720))
    scale = max(1280 / w, 720 / h)
    g = ImageDraw.Draw(view)
    snap = dict(boxes=a["prompts"])
    boxes = sorted(snap["boxes"], key=lambda b: b[0])
    for i, b in enumerate(boxes):
        x, y, r, v = (
            (np.array(b) * scale - [(w * scale - 1280) / 2, (h * scale - 720) / 2] * 2)
            .round()
            .astype(int)
        )
        x -= 4
        y -= 4
        r += 4
        v += 4
        g.rectangle((x - 2, y - 2, r + 2, v + 2), outline="#172836", width=8)
        g.rectangle((x, y, r, v), outline="#ffda56", width=6)
        mid = (x + r) // 2
        lab = "Unknown object"
        f = c.font(42, True)
        width = round(f.getlength(lab)) + 36
        tx = max(12, min(1280 - width - 12, mid - width - 64 if not i else mid + 64))
        ty = max(18, min(y - 92, 113 + 28 * i))
        end = tx + width - 25 if not i else tx + 25
        pts = [(mid, y), (mid, y - 33), (end, ty + 65)]
        g.line(pts, fill=navy, width=10)
        g.line(pts, fill="#ffda56", width=6)
        g.rounded_rectangle((tx, ty, tx + width, ty + 66), radius=10, fill=navy)
        g.text((tx + 18, ty + 33), lab, font=f, anchor="lm", fill="#ffda56")
    return view


def panel(x, title, im, subtitle):
    box(x, 583, 482, 302, white, 9)
    txt(x + 13, 605, title, 20, navy, True)
    tile(x + 9, 625, 464, 218, im)
    txt(x + 14, 864, subtitle, 17, muted)


def scene_panels(a, u, now):
    token = ("06" if c.st else "03") + "-" + str(a["seq"])
    panel(31, "1   Local unknown detection", a["labelled"], "UnSniffer   /   Input frame")
    if not now:
        panel(
            529,
            "2   Look-forward   /   Fixed frame",
            a["mask"],
            "SAM masks (green)   /   Lane overlay (yellow)",
        )
    else:
        photos = [p for ts, p in a["zoom"] if ts <= u + 0.001]
        panel(
            529,
            "2   Look-forward   /   Camera",
            read(photos[-1]) if photos else a["raw"],
            "Tracking targets" if photos else "Aiming at the selected region",
        )


def output(a, u):
    ok = a["event"] == "apply"
    x = 1040
    tone = cyan if ok else saffron
    txt(x, 608, "3   Decision tree output", 22, white, True)
    if c.st:
        tr = a["tree"]
        side = tr["action"]
        rows = [
            ("Predicted gain", f"{a['gain']:.1f}%"),
            ("Clearance", f"L {tr['left_m']:+.2f} m   /   R {tr['right_m']:+.2f} m"),
            ("Maneuver", "Pass on the " + side),
            ("Time left", f"{a['lead']:.2f} s   /   3.50 s required"),
        ]

        action = (
            ("Bypass " + side + ", then return" if a["group"] == 0 else "Bypass on the " + side)
            if ok
            else "Keep local route and bounds"
        )
    else:
        rows = [
            ("Predicted gain", f"{a['gain']:.1f}%"),
            ("Path offset", f"Doghouse {a['tree']['offset_m'][0]:.2f} m"),
            ("Maneuver", "Follow the mapped turn"),
            ("Simulated reply age", f"{a['age']:.2f} s   /   2.50 s limit"),
        ]
        action = "Shrink doghouse and truck boxes"
    for i, (k, v) in enumerate(rows):
        txt(x, 651 + i * 38, k, 18, pale)
        txt(1554, 651 + i * 38, v, 19, white, True, "rm")
    box(x, 789, 521, 88, "#134754" if ok else "#513738", 9)
    txt(x + 16, 813, "MPC UPDATE" if ok else "REJECTED   /   LATE REPLY", 16, tone, True)
    txt(x + 16, 849, action, 23, white, True)


def pane(u, a, idx, phase):
    pos = xyego(u)
    v = np.linalg.norm(c.pose[np.argmin(abs(c.pose[:, 0] - u)), 3:])
    c.page = Image.new("RGB", (1600, 900), "#f1f6fa")
    c.draw = ImageDraw.Draw(c.page)
    txt(795, 37, f"1×   /   SIM  {u:05.1f} s", 19, muted, True, "rm")
    txt(34, 37, "SIGMA", 31, teal, True)
    txt(
        188,
        37,
        c.kind + "   /   " + ("Highway" if c.st else "Intersection"),
        26,
        navy,
        True,
    )
    box(818, 16, 187, 42, teal, 8)
    txt(912, 37, "FAST SYSTEM", 19, white, True, "mm")
    txt(1026, 37, "Local MPC continues driving", 24, navy, True)
    tile(33, 76, 665, 399, read(near(c.chase, u)))
    label(47, 90, "CARLA   /   CHASE")
    tile(713, 76, 396, 222, read(near(c.front, u)))
    label(726, 88, "FRONT")
    box(1124, 76, 443, 222, white, 9)
    now = phase is not None and phase < 1
    dt = u - a["stamp"]
    dist = distance(a, u) if now else a["distance"]
    if phase is None:
        line = "Following the local plan"
    elif now:
        line = "MPC active during inference"
    elif a["event"] != "apply":
        line = "Local plan retained"
    elif c.st:
        line = a["tree"]["action"].title() + " bypass" + (" and return" if a["group"] == 0 else "")
    else:
        line = "Turn with updated boxes"
    txt(1144, 106, line, 23, teal, True)
    txt(1144, 159, "Speed", 20, muted)
    txt(1540, 159, f"{v:.1f} m/s", 24, navy, True, "rm")
    if phase is None:
        txt(1144, 210, "Route", 20, muted)
        txt(1540, 210, "Map reference", 22, navy, True, "rm")
        txt(1144, 259, "Obstacle bounds", 20, muted)
        txt(1540, 259, "Inflated", 22, gold, True, "rm")
    else:
        txt(1144, 210, "Sim time elapsed" if now else "Wall time to update", 20, muted)
        txt(
            1540,
            210,
            f"{max(0, dt if now else a['latency']):.2f} s",
            24,
            navy,
            True,
            "rm",
        )
        txt(1144, 259, "Travel since capture", 20, muted)
        txt(1540, 259, f"{dist:.2f} m", 24, teal, True, "rm")
    center = (
        [np.clip(pos[0] + 17, 128, 192), -143.5]
        if c.st
        else [np.clip(pos[0] - 12, -49, -17), np.clip(pos[1] - 5, 145, 151)]
    )
    c.chart(713, 311, 854, 128, u, center, 7.6 if c.st else 4.65)
    for x, col, s in [
        (719, teal, "Ego path"),
        (901, blue, "Reference"),
        (1100, c.ink, "Object"),
        (1264, c.coral, "Inflated boundary"),
    ]:
        box(x, 456, 26, 8, col, 2)
        txt(x + 36, 460, s, 18, muted, True)
    box(0, 494, 1600, 410, dark, 0)
    txt(34, 532, "SLOW SYSTEM", 21, cyan, True)
    txt(263, 532, "Forward simulation and cloud assistance", 23, white, True)
    if phase is None:
        txt(1560, 532, "Monitoring the scene", 21, pale, True, "rm")
        im = read(near(c.front, u))
        card(34, "Local camera", im, "Current view from the moving vehicle")
        txt(525, 645, "Local MPC is active.", 31, white, True)
        txt(525, 705, "The detector checks upcoming obstacles.", 24, pale)
        if c.st and u >= retry:
            txt(
                525,
                821,
                "Earlier request withheld by the 3.5 s maneuver check.",
                20,
                saffron,
            )
        txt(525, 766, "Accepted updates appear below as the vehicle moves.", 22, pale)
        return
    ok = a["event"] == "apply"
    accent = cyan if ok else saffron
    if now:
        txt(
            1560,
            532,
            f"Inference running    /    {max(0, dt):.1f} s elapsed",
            21,
            white,
            True,
            "rm",
        )
    else:
        txt(
            1560,
            532,
            "Decision    /    " + ("Update applied" if ok else "Update withheld"),
            22,
            accent,
            True,
            "rm",
        )
    bar(35, 566, 1526, phase, cyan if now else accent)
    if now:
        txt(35, 553, "Input frame", 14, pale)
        txt(1560, 553, "Controller decision", 14, pale, False, "rm")
    scene_panels(a, u, now)
    x = 1040
    if now:
        phases = [
            ("Detection + 32 rollouts", a["request"]),
            ("Cloud UnSniffer", a["sam"]),
            ("SAM segmentation", a["reply"]),
            ("Decision tree and timing check", a["sim"]),
        ]
        for i, (name, end) in enumerate(phases):
            start = a["stamp"] if not i else phases[i - 1][1]
            color = cyan if u >= end else white if u >= start else "#829cb2"
            y = 620 + i * 53
            box(x, y - 13, 28, 28, color, 14)
            txt(x + 14, y, str(i + 1), 15, navy, True, "mm")
            txt(x + 43, y, name, 21, color, True)
            if u >= end:
                txt(1558, y, "Done", 18, cyan, True, "rm")
            elif u >= start:
                txt(1558, y, "Active", 18, white, True, "rm")
        msg = (
            f"Predicted gain   {a['gain']:.1f}%"
            if u >= a["request"]
            else "Estimating the planning gain"
        )
        txt(x, 841, msg, 23, cyan, True)
        txt(x, 877, "Stage timing estimated from logs", 16, pale)
    else:
        output(a, u)


# Use a common view for the two panels so changes in obstacle size are visible.
def before_after(a, u):
    ok = a["event"] == "apply"
    box(24, 580, 998, 312, dark, 0)
    idx = a["ids"]
    base = a["stamp"]
    e = a["sim"] + 0.4
    orig, b = c.objects(base)
    _, new = c.objects(e)
    center = orig[idx].mean((0, 1))
    if c.st:
        center[1] = -143.5
    for col, t in enumerate([base, e]):
        x = 32 + 498 * col
        box(x, 590, 482, 286, white, 8)
        txt(
            x + 14,
            615,
            "Before" if col == 0 else ("After update" if ok else "No change"),
            19,
            navy,
            True,
        )
        c.chart(x + 10, 638, 459, 161, t, center, 11 if c.st else 10, idx, ego=False)
        for k, j in enumerate(idx):
            label = ("ID " + str(j)) if c.st else ["Doghouse", "Truck"][k]
            txt(x + 14, 818 + 31 * k, label, 17, muted, True)
            txt(
                x + 426,
                818 + 31 * k,
                c.dimensions((b if col == 0 else new)[j]),
                18,
                teal if col and ok else gold,
                True,
                "rm",
            )


def publish(u, desc, repeat=1):
    """Write a frame and record its simulation and playback timestamps."""
    global total
    if preview:
        if desc:
            c.page.save(out / (desc + ".jpg"), quality=93)
    else:
        data = c.page.tobytes()
        for _ in range(repeat):
            process.stdin.write(data)
    if u:
        records.append([c.kind, round(u, 6), total / 10, desc])
    total += repeat


# Advance the display on the simulation timeline, independently of rendering speed.
def film(t):
    """Render a continuous drive with inference panels tied to accepted updates."""
    prepare(t)
    active = c.pose[np.hypot(*c.pose[:, 3:5].T) > 0.15, 0]
    begin = active.min() - 0.6
    end = active.max() + 0.4
    major = c.events[:2] if c.st else c.events[:1]
    if not major:
        raise RuntimeError("No accepted update to render")
    print("times", begin, end, total / 10, flush=True)
    cursor = begin
    for idx, a in enumerate(major):
        name = t + "-" + str(a["seq"])
        frames = [v for v, p in c.chase if cursor - 0.001 <= v < a["stamp"] - 0.001]
        for j, u in enumerate(frames):
            if preview and j != 0:
                continue
            pane(u, major[idx - 1] if idx else a, idx, 1 if idx else None)
            if idx:
                before_after(major[idx - 1], u)
            publish(u, name + "-approach")
        print("begin", name, total / 10, flush=True)
        inference = [u for u, _ in c.chase if a["stamp"] - 0.001 <= u < a["sim"] - 0.001]
        for j, u in enumerate(inference):
            if preview and j not in [0, 10, 30, 44, 49]:
                continue
            pane(u, a, idx, max(0, (u - a["stamp"]) / a["age"]))
            publish(u, name + "-" + str(j))
        limit = major[idx + 1]["stamp"] if idx + 1 < len(major) else end
        frames = [v for v, p in c.chase if a["sim"] - 0.001 <= v < limit - 0.001]
        print("decision", name, total / 10, len(frames), flush=True)
        for j, u in enumerate(frames):
            if preview and j not in [0, 12, 30, len(frames) - 4]:
                continue
            pane(u, a, idx, 1)
            if 25 <= j < 49:
                before_after(a, u)
            publish(u, name + "-post" + str(j))
        cursor = limit


if __name__ == "__main__":
    preview = "preview" in sys.argv
    total = 0
    records = []
    if not preview:
        process = subprocess.Popen(
            [
                c.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1600x900",
                "-r",
                "10",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "8",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-r",
                "30",
                str(out / "SIGMA-Decision.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    towns = [
        t
        for t in ("06", "03")
        if (out / ("Town" + t)).exists()
        and (not {"03", "06"}.intersection(sys.argv[2:]) or t in sys.argv[2:])
    ]
    retry = (
        min(
            (
                v["sim"]
                for v in c.lines(c.root("06") / "online/controller.jsonl")
                if v["event"] == "insufficient_lead"
            ),
            default=float("inf"),
        )
        if "06" in towns
        else float("inf")
    )
    for t in towns:
        film(t)
    if not preview:
        for town in ["Town" + t for t in towns]:
            pts = np.array([r[1:3] for r in records if r[0] == town])
            expected = np.diff(pts, axis=0)
            print(
                town,
                len(pts),
                pts[0],
                pts[-1],
                expected.min(0),
                expected.max(0),
                flush=True,
            )
            assert np.allclose(expected, [0.1, 0.1], atol=0.00001)
        (out / "decision-clock.json").write_text(json.dumps(records, indent=1))
        process.stdin.close()
        assert process.wait() == 0
    print(total / 10)
