"""Grant-clustered bootstrap for GiveWell's resolved forecasts.

Forecasts on the same grant fail or succeed together, so resample whole grants (pages), not forecasts.
Reports a 95% interval for: mean stated minus share that came true (all, good-news only, timelines),
and the Brier score minus the always-say-the-base-rate Brier.
Input: output/forecasts_tagged.csv (from classify_forecasts.py). Output: printed, and output/bootstrap_gap.md.
"""
import numpy as np
import pandas as pd

fc = pd.read_csv("analysis/givewell-forecasts/output/forecasts_tagged.csv")
res = fc[fc.out.notna() & fc.p.notna()].copy()
print(f"Resolved forecasts: {len(res)} from {res.file.nunique()} grant pages")
assert len(res) == 91, len(res)  # anchor: 91 resolved forecasts across 37 grant pages

rng = np.random.default_rng(20261029)
B = 5000

def boot(d, label):
    groups = [g[["p", "out"]].to_numpy() for _, g in d.groupby("file")]
    k = len(groups)
    gaps, dbrier = np.empty(B), np.empty(B)
    for b in range(B):
        x = np.concatenate([groups[i] for i in rng.integers(0, k, k)])
        p, o = x[:, 0], x[:, 1]
        gaps[b] = p.mean() - o.mean()
        dbrier[b] = ((p - o) ** 2).mean() - ((o.mean() - o) ** 2).mean()
    p, o = d.p.to_numpy(), d.out.to_numpy()
    gap = p.mean() - o.mean()
    db = ((p - o) ** 2).mean() - ((o.mean() - o) ** 2).mean()
    lo, hi = np.percentile(gaps, [2.5, 97.5]); blo, bhi = np.percentile(dbrier, [2.5, 97.5])
    return dict(group=label, n=len(d), grants=k, stated=f"{p.mean():.0%}", came_true=f"{o.mean():.0%}",
                gap=f"{gap*100:+.0f} pts", gap_95=f"{lo*100:+.0f} to {hi*100:+.0f}",
                brier_minus_base=f"{db:+.3f}", brier_95=f"{blo:+.3f} to {bhi:+.3f}")

good = res[res.direction == "good"]
rows = [boot(res, "All resolved"), boot(good, "Good-news only"),
        boot(good[good.type == "timeline"], "Timelines (good-news)"),
        boot(good[good.type == "result"], "Measured results (good-news)")]
t = pd.DataFrame(rows)
print(t.to_string(index=False))
with open("analysis/givewell-forecasts/output/bootstrap_gap.md", "w", encoding="utf-8") as f:
    f.write("Gap = mean stated probability minus share that came true (positive = over-optimistic). "
            "Brier minus base = GiveWell's Brier score minus always saying the base rate (negative = GiveWell adds skill). "
            f"95% intervals from {B} grant-clustered bootstrap draws, seed 20261029.\n\n")
    f.write("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n")
    for r in t.itertuples(index=False):
        f.write("| " + " | ".join(map(str, r)) + " |\n")
