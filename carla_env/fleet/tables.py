"""Apply each policy to the same paired CARLA records."""

import measure, sys
import junction
import itertools, pandas as pd, numpy as np

p = measure.root
mode = sys.argv[1]
source = p if mode in ("forecast", "all", "live") else measure.data_root
measure.calculate(p if mode == "live" else measure.data_root)
sc = ["Town03", "Town06", "Town04-1", "Town04-2"]
raw = pd.read_csv(source / "fleet_windows.csv")
assert len(raw) == 2880 and raw.groupby(["seed", "scene"]).size().eq(32).all()
sim = raw.groupby(["seed", "scene"])[["h35", "h50", "h100", "h150"]].mean()
f = pd.read_csv(source / "scores.csv")
a = (
    f.query("steps==35")
    .set_index("scene")[["ocp"]]
    .join(sim.groupby("scene").h35.mean().rename("sigma"))

)
if set(a.index) != set(sc[:3]) or not np.isfinite(a.to_numpy()).all():
    raise ValueError("Incomplete forecast for the three paired routes")
a.loc["Town04-2"] = junction.load_score(source / "junction.json")
a = a.loc[sc]
a.to_csv(p / "VIIa.csv")
# The fourth route has a single shared drive in the published protocol.
# A different observation that changes the decision needs its own assisted drive.
if a.loc["Town04-2"].abs().max() > 1e-10:
    raise ValueError("Town04-2 has nonzero gain. Collect its assisted branch before scheduling.")
d = pd.read_csv(p / "drives.csv").set_index(["scene", "assisted", "trial"])
assert len(d) == 70
# Keep all paired drives. Each policy uses the same ten records per branch.
metrics = ["ADE_cm", "Gap_cm", "MeanCTE_m", "MaxCTE_m", "Length_m", "Time_s"]
from functools import lru_cache


@lru_cache(None)
def drive(selected, i):
    b = pd.DataFrame([d.loc[s, int(s in selected and s != sc[-1]), i] for s in sc])
    return list(b.iloc[:3][metrics].mean()) + [b.Length_m.sum(), b.Time_s.sum()]


orders = []


def rank(v):
    return sorted([k for k in v if v[k] > 0], key=lambda k: -v[k])


for n, h in [(2, 35), (2, 50), (2, 100), (2, 150), (1, 50), (1, 100), (1, 150)]:
    v = f[f.steps == h].set_index("scene")
    O = v.ocp.to_dict()
    for m, seq in [
        ("Local only (RDA)", [[]]),
        ("EDF", [v.deadline.sort_values().index.tolist()]),
        ("EARN", [rank(v.earn.to_dict())]),
        ("ODCT + FIFO", itertools.permutations(sc)),
        ("OCP", [rank(O)]),
        ("OCP + FIFO", itertools.permutations(sc[:3])),
        ("SIGMA", [rank(x.to_dict()) for _, x in sim["h" + str(h)].unstack().iterrows()]),
    ]:
        for j, q in enumerate(seq):
            chosen = tuple([k for k in q if m != "OCP + FIFO" or O[k] > 0][:n])
            gain = sum(v.at[s, "realized"] for s in chosen if s != sc[-1]) / 3
            orders.append(
                [
                    m,
                    n,
                    h / 10,
                    j,
                    "+".join(chosen),
                    gain,
                    *np.mean([drive(chosen, i) for i in range(1, 11)], axis=0),
                ]
            )
r = pd.DataFrame(
    orders,
    columns=[
        "method",
        "slots",
        "window",
        "order",
        "selected",
        "gain",
        *metrics,
        "fleet_m",
        "fleet_s",
    ],
)
r.to_csv(p / "orders.csv", index=False)
g = r.groupby(["method", "slots", "window"], sort=False).mean(numeric_only=True)
b = g.gain.unstack(["slots", "window"])
b.columns = [f"{s}_{w}" for s, w in b.columns]
b["one_avg"] = b.iloc[:, -3:].mean(axis=1)
t = g.xs((2, 3.5), level=["slots", "window"])[metrics].copy()
t["one_ADE_cm"] = g.xs((1, 5.0), level=["slots", "window"]).ADE_cm
four = g.xs((2, 3.5), level=["slots", "window"])[["fleet_m", "fleet_s"]].copy()
for key, tbl in [("VIIb", b), ("VIII", t), ("four", four)]:
    print(tbl.round(3).to_string())
    tbl.to_csv(p / (key + ".csv"))
print(r.query('method=="SIGMA"').groupby(["slots", "window", "selected"]).size())
# Compare both forecasts against the same box correction under matched margins.
if "matched_ocp" in f:
    errors = f[["scene", "steps", "matched_ocp", "realized"]].copy()
    errors["sigma"] = [
        sim.loc[(slice(None), s), "h" + str(h)].mean() for s, h in zip(f.scene, f.steps)
    ]
    errors.to_csv(p / "calibration.csv", index=False)
    print(
        "Matched MAE (percentage points)",
        errors[["matched_ocp", "sigma"]].sub(errors.realized, axis=0).abs().mean(),
    )
