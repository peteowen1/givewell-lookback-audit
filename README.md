# GiveWell Forecast Calibration, Lookback Volatility & the Monitoring Haircut

Reproducible empirical audit of GiveWell's historical grant forecasts, cost-effectiveness lookback revisions, routine multi-year charity renewals, and independent survey verification (`2020-2026`).

Companion repo to [`charity-ce-uncertainty`](https://github.com/peteowen1/charity-ce-uncertainty), [`famine-early-warning-audit`](https://github.com/peteowen1/famine-early-warning-audit), and [`eyesight-cea-australia`](https://github.com/peteowen1/eyesight-cea-australia).

> **How to read `x` / `xCash` (multiples of cash):** GiveWell benchmarks every charity against **GiveDirectly** unconditional cash transfers (`1x cash` ≈ **US$1,248 per DALY-equivalent** under GiveWell's Oct 2026 moral weights). GiveWell's `8x–10x` funding bar corresponds to ~US$125–$156 per DALY-equivalent. **SDU** = independent Survey Delivery Unit; **VoI** = expected Value of Information.

---

## Key Empirical Findings

### 1. Resolved Grant Forecasts (`analysis/givewell-forecasts/`)
Grant-clustered bootstrap across **91 resolved GiveWell grant forecasts across 37 grant pages** (5,000 draws, seed `20261029`):

| Group | `n` | Grants | Mean Stated | Realised | Gap (95% CI) | Brier vs Base Rate (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| **All resolved** | 91 | 37 | 57% | 40% | **+18 pts** (+7 to +29) | +0.012 (-0.038 to +0.077) |
| Good-news only | 82 | 37 | 58% | 38% | **+20 pts** (+9 to +31) | +0.014 (-0.044 to +0.086) |
| **Timelines (good-news)** | 26 | 13 | 61% | 19% | **+42 pts** (+29 to +53) | +0.140 (+0.025 to +0.266) |
| **Measured results (good-news)** | 13 | 8 | 53% | 85% | **-32 pts** (-49 to -15) | +0.109 (+0.035 to +0.267) |

![GiveWell forecast calibration gap by forecast type](analysis/givewell-forecasts/output/01-optimism-by-type.png)

### 2. Formal Lookbacks vs Routine Multi-Year Renewals (`analysis/givewell-lookback-ledger/`)
To test whether formal published lookbacks suffer from selection bias (only publishing big surprises), we compiled **50 routine multi-year Top-Charity renewal transitions** (`2020-2026`) across all 5 GiveWell Top Charities alongside **7 core formal lookbacks**:

- **Formal published lookbacks (`N = 7`):** `SD(log(CE_revised / CE_initial)) = 0.77` (1-sigma band `0.46x` to `2.16x`).
- **Routine multi-year renewals (`N = 50`):** `SD(log ratio) = 0.502` (1-sigma band `0.61x` to `1.65x`, annualized `0.369`; excluding Deworm the World Kenya: `0.433`) — confirming **~34.9% lookback selection bias**, while still showing `40%` of routine renewals swing `>= 30%` and `30.3%` (`10/33`) of grants initially `>= 10x` later drop below `10x`.
- **By charity (routine median ratio / `SD(log ratio)`):** AMF ITNs `0.94x` / `0.33`; Malaria Consortium SMC `1.00x` / `0.36`; Helen Keller VAS `0.71x` / `0.44`; New Incentives CCT `1.15x` / `0.23`; Deworm the World `1.40x` / `1.32`.

![Routine renewals vs formal lookbacks selection bias](analysis/givewell-lookback-ledger/output/02_routine_renewals_selection_bias_w27.png)

### 3. The Monitoring Haircut & Survey Delivery Unit (SDU) Value of Information
- **Empirical Monitoring Haircut (`5` documented routine-vs-independent verification pairs):** Independent field surveys average **`0.80x`** (`-20.4%` mean haircut) of routine internal grantee monitoring (DSW Kenya `0.65x`, DSW Malawi/Uganda `0.75x`, AMF DRC PDM `0.83x`, Deworm the World `0.85x`, Malaria Consortium EoC/EoR `0.90x`).
- **Live Oct 2026 Malaria Portfolio Stress Test (`28` programs, `10,000` draws):** `20/28` clear `10x` on point estimates, `19/28` retain `>= 50%` probability under independent survey verification, and `17/28` under unverified routine monitoring (`14/28` at `>= 75%` confidence).
- **SDU Value of Information (`20,000` three-year simulations):** Expected VoI of GiveWell's July 2026 `$6M-$20M` IDinsight/IPA Survey Delivery Units = **`13.3x`** at the `$13M` midpoint (`8.6x` at `$20M`, `34.4%` prob `> 10x` — closely matching GiveWell's own published `13x` / `40%` estimate).

![GiveWell lookback ledger and monitoring haircut](analysis/givewell-lookback-ledger/output/01_givewell_lookback_and_haircut.png)

---

## Reproducing Locally

Requires Python 3.10+ with `numpy`, `pandas`, `matplotlib`, `scipy`, and `pytest`.

```bash
# Run full automated reproducibility checks
python -m pytest tests/ -v

# Re-run individual scripts from the repo root
python analysis/givewell-forecasts/bootstrap_gap.py
python analysis/givewell-lookback-ledger/01_lookback_and_monitoring_haircut.py
python analysis/givewell-lookback-ledger/02_routine_renewals_panel_w27.py
```

## License

MIT (see [`LICENSE`](LICENSE)). Underlying GiveWell grant pages and cost-effectiveness sheets remain subject to GiveWell's source licences.
