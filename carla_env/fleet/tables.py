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
sim = raw.groupby(["seed", "scene"])[["h30", "h40", "h50"]].mean()
f = pd.read_csv(source / "scores.csv")
a = (
    f.query("steps==40")
    .set_index("scene")[["ocp"]]
    .join(sim.groupby("scene").h40.mean().rename("sigma"))
    .join(f.query("steps==40").set_index("scene").realized.rename("real"))
)
if set(a.index) != set(sc[:3]) or not np.isfinite(a.to_numpy()).all():
    raise ValueError("Incomplete forecast for the three paired routes")
junction_scores = {h: junction.load_score(source / "junction.json", h) for h in (30, 40, 50)}
a.loc["Town04-2"] = junction_scores[40]
a = a.loc[sc]
a.to_csv(p / "VIIa.csv")
# Keep the full-precision, scene-indexed file for the video and analysis scripts.
paper = a.T.rename(index={"ocp": "OCP", "sigma": "SIGMA", "real": "Real"})
paper.to_csv(p / "VIIa_paper.csv", index_label="Scenario", float_format="%.2f")
# The fourth route has a single shared drive in the published protocol.
# A different observation that changes the decision needs its own assisted drive.
if pd.DataFrame(junction_scores).abs().max().max() > 1e-10:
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


for n, h in itertools.product((2, 1), (30, 40, 50)):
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
blocks = []
for slots, name in [(2, "two"), (1, "one")]:
    block = g.gain.xs(slots, level="slots").unstack("window")
    block.columns = [f"{slots}_{w}" for w in block.columns]
    block[name + "_avg"] = block.mean(axis=1)
    blocks.append(block)
b = pd.concat(blocks, axis=1).reindex(r.method.unique())
# Vehicle selection sets the branch for the entire drive. These examples
# distinguish the second slot at 4 s and the sole slot at 5 s.
two = g.xs((2, 4.0), level=["slots", "window"])
one = g.xs((1, 5.0), level=["slots", "window"])
# Keep the full set for direct comparison of either budget on the same metrics.
columns = metrics + ["fleet_m", "fleet_s"]
two[columns].join(one[columns].add_prefix("one_")).to_csv(p / "VIII_all.csv")
common = ["Gap_cm", "fleet_m", "Time_s"]
t = two[["ADE_cm", *common]].join(one[["MaxCTE_m", *common]].add_prefix("one_"))
four = g.xs((2, 4.0), level=["slots", "window"])[["fleet_m", "fleet_s"]].copy()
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
