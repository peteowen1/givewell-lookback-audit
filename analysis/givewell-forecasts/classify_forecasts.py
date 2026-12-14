"""Tag each GiveWell grant forecast by TYPE and by DIRECTION, then re-check calibration.

Rule-based keyword tags, so they are rough: a random sample is printed for a hand check.
  type:      timeline (something gets done by a date), spending (GiveWell funds/recommends/spends),
             cost-effectiveness (x cash, cost per, CEA), result (an outcome, coverage, effect, rate),
             other.
  direction: bad = the forecast event is bad news for the programme (stockouts, unable, delay, fail,
             attrition, below...), so it "coming true" is not over-optimism. Everything else = good.
Input/output: output/forecasts.csv -> output/forecasts_tagged.csv
"""
import re
import numpy as np
import pandas as pd

fc = pd.read_csv("analysis/givewell-forecasts/output/forecasts.csv")
fc = fc[~fc.header.fillna("").str.contains("document")].copy()
r = fc.resolution.fillna("").str.strip()
fc["out"] = np.where(r.str.match(r"^Yes"), 1, np.where(r.str.match(r"^No"), 0, np.nan))
txt = fc.prediction.fillna("").str.lower()

def tag_type(s):
    if re.search(r"\bx cash|cost-effective|cost per|\bcea\b|times cash|\d+x\b", s): return "cost-effectiveness"
    if re.search(r"givewell (will )?(fund|recommend|spend|make|grant|direct)|we (will )?(fund|recommend|make a|direct)|additional grant|follow-on|renewal|top charity", s): return "spending"
    if re.search(r"complete|published|begin|start|launch|finish|submit|receive|share|have (been )?(collected|conducted|run)|baseline|endline|enrol|recruit|by (january|february|march|april|may|june|july|august|september|october|november|december)", s): return "timeline"
    if re.search(r"coverage|rate|effect|reduc|increase|decrease|find|estimate|mortality|adoption|percent|%|believe|confident", s): return "result"
    return "other"

BAD = r"unable|stockout|stock-out|disrupt|fail|delay|attrition|insecurity|shut ?down|suspend|not be able|will not|won't|lower than|below|fewer than|less than|drop|decline|negative|harm|adverse|problem|concern|worse"
fc["type"] = txt.map(tag_type)
fc["direction"] = np.where(txt.str.contains(BAD), "bad", "good")
fc.to_csv("analysis/givewell-forecasts/output/forecasts_tagged.csv", index=False)

res = fc[fc.out.notna() & fc.p.notna()]
print(f"All forecasts by type (n={len(fc)}):"); print(fc.type.value_counts().to_string())
print(f"\nResolved (n={len(res)}): by type and direction")
g = res.groupby(["type", "direction"]).agg(n=("out", "size"), mean_stated=("p", "mean"), came_true=("out", "mean")).round(2)
print(g.to_string())
good = res[res.direction == "good"]
print(f"\nGood-news forecasts only: n={len(good)}, mean stated {good.p.mean():.2f}, came true {good.out.mean():.2f}, "
      f"Brier {((good.p - good.out) ** 2).mean():.3f} vs base-rate Brier {((good.out.mean() - good.out) ** 2).mean():.3f}")
print("\nHand-check sample (type, direction, text):")
for _, x in fc.sample(12, random_state=3).iterrows():
    print(f"  [{x.type} / {x.direction}] {str(x.prediction)[:120]}")
