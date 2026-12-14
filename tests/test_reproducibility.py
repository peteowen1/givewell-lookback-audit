import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_gap_reproduces_91_resolved_forecasts():
    res = subprocess.run(
        [sys.executable, str(ROOT / "analysis" / "givewell-forecasts" / "bootstrap_gap.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Resolved forecasts: 91 from 37 grant pages" in res.stdout
    md = (ROOT / "analysis" / "givewell-forecasts" / "output" / "bootstrap_gap.md").read_text(encoding="utf-8")
    assert "| All resolved | 91 | 37 | 57% | 40% | +18 pts |" in md
    assert "| Timelines (good-news) | 26 | 13 | 61% | 19% | +42 pts |" in md


def test_lookback_and_monitoring_haircut_reproduces():
    subprocess.run(
        [sys.executable, str(ROOT / "analysis" / "givewell-lookback-ledger" / "01_lookback_and_monitoring_haircut.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(
        (ROOT / "analysis" / "givewell-lookback-ledger" / "results_lookback_haircut_32_33.json").read_text(encoding="utf-8")
    )
    assert round(float(data["core_grant_lookbacks"]["sd_log_ratio"]), 2) == 0.77
    assert round(float(data["monitoring_haircut"]["unverified_mean_ratio"]), 2) == 0.80
    assert (ROOT / "analysis" / "givewell-lookback-ledger" / "output" / "01_givewell_lookback_and_haircut.png").exists()


def test_routine_renewals_panel_reproduces():
    subprocess.run(
        [sys.executable, str(ROOT / "analysis" / "givewell-lookback-ledger" / "02_routine_renewals_panel_w27.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(
        (ROOT / "analysis" / "givewell-lookback-ledger" / "results_routine_renewals_w27.json").read_text(encoding="utf-8")
    )
    assert data["n_routine_transitions"] == 50
    assert round(float(data["routine_sd_log_ratio"]), 3) == 0.502
    assert (ROOT / "analysis" / "givewell-lookback-ledger" / "output" / "02_routine_renewals_selection_bias_w27.png").exists()
