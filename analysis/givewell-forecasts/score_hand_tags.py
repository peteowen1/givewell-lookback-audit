"""Re-score GiveWell's 91 resolved forecasts using hand tags (hand_tags.csv) instead of keyword tags.

hand_tags.csv rows R00-R90 follow the order of the resolved forecasts in forecasts_tagged.csv.
Rules: drop R83-R85 (ESPEN: three exclusive ranges all resolved No, inconsistent). Drop neutral rows
(neither outcome is good news for the programme). Flip bad-news rows (p -> 1-p, outcome -> 1-outcome) so
every row reads "the good outcome happens", and positive gap = over-optimistic.
Interval: 5,000 draws resampling whole grants. Output: printed and output/hand_tag_gap.md.
"""
import numpy as np
import pandas as pd

fc = pd.read_csv("analysis/givewell-forecasts/output/forecasts_tagged.csv")
res = fc[fc.out.notna() & fc.p.notna()].reset_index(drop=True)
tags = pd.read_csv("analysis/givewell-forecasts/hand_tags.csv")
assert len(res) == len(tags) == 91
res = pd.concat([res, tags], axis=1)
assert res.loc[83:85, "prediction"].str.contains("ESPEN").all()  # anchor: rows line up
assert res.loc[68, "prediction"].startswith("Our estimate of the cost per child")

d = res[~res.flag.fillna("").str.startswith("exclusive-set:ESPEN") & (res.hand_direction != "neutral")].copy()
bad = d.hand_direction == "bad"
d.loc[bad, "p"] = 1 - d.loc[bad, "p"]; d.loc[bad, "out"] = 1 - d.loc[bad, "out"]
print(f"Scored: {len(d)} of 91 (dropped {91 - len(d)}: ESPEN 3, neutral {int((res.hand_direction == 'neutral').sum()) - 3}); flipped bad-news rows: {int(bad.sum())}")

rng = np.random.default_rng(20261029); B = 5000
def boot(x, label):
    groups = [g[["p", "out"]].to_numpy() for _, g in x.groupby("file")]; k = len(groups)
    gaps = np.array([(lambda a: a[:, 0].mean() - a[:, 1].mean())(np.concatenate([groups[i] for i in rng.integers(0, k, k)])) for _ in range(B)])
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return dict(group=label, n=len(x), grants=k, stated=f"{x.p.mean():.0%}", came_true=f"{x.out.mean():.0%}",
                gap=f"{(x.p.mean() - x.out.mean())*100:+.0f} pts", gap_95=f"{lo*100:+.0f} to {hi*100:+.0f}",
                gap_pts=round((x.p.mean() - x.out.mean())*100, 1), lo_pts=round(lo*100, 1), hi_pts=round(hi*100, 1))
rows = [boot(d, "All scored")] + [boot(d[d.hand_type == t], t) for t in ["delivery", "external", "decision", "cost-effectiveness", "result"]]
t = pd.DataFrame(rows)
t[["group", "n", "grants", "gap_pts", "lo_pts", "hi_pts"]].to_csv("analysis/givewell-forecasts/output/hand_tag_gap.csv", index=False)
t = t.drop(columns=["gap_pts", "lo_pts", "hi_pts"]); print(t.to_string(index=False))
with open("analysis/givewell-forecasts/output/hand_tag_gap.md", "w", encoding="utf-8") as f:
    f.write("Gap = mean stated probability of the good outcome minus share where it happened (positive = over-optimistic). "
            f"Hand tags; ESPEN and neutral rows dropped, bad-news rows flipped. 95% intervals: {B} grant-clustered draws.\n\n")
    f.write("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n")
    for r in t.itertuples(index=False):
        f.write("| " + " | ".join(map(str, r)) + " |\n")
