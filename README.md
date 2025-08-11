# Phase‑Adaptive ML Trading System (ETH‑USD)

> **TL;DR** — Regime‑aware pipeline with deterministic phase labeling (bull / sideways / bear). **Production today:**
> daily **bear‑regime XGBoost** on ETH‑USD with Optuna tuning and VectorBT backtests. **2024–2025 test:** Sharpe ≈ **1.95**,
> Total Return ≈ **24.3%**, Max DD ≈ **20%**. **Deep models (TFT/ensembles)** are staged for **hourly data** where there is
> sufficient sample size; on daily cadence they’re intentionally not deployed.

---

## Why this project

Crypto behaves very differently across regimes; a single stationary model under‑performs. This repository focuses on:

* **Deterministic, forward‑secure phase labeling** (no look‑ahead) configurable per asset via YAML.
* **Specialised ML per phase**, starting with **bear** where asymmetry (crashes) creates opportunity.
* A **reproducible E2E pipeline**: raw data → features → phase labels → hyper‑parameter search → backtest.

Engineering-wise, the emphasis is on **data contracts**, **repeatability**, and **clear promotion criteria** for models.

---

## Current scope (Aug 2025)

* **Assets:** `ETH-USD` only (configured). Unsupported assets are **refused** by the CLI with a list of allowed ones.
* **Phases:** `bull`, `sideways`, `bear` (3 regimes).
* **Production model:** **XGBoost** for the **bear** regime (daily data), tuned with time‑aware CV.
* **Deep models (TFT / hybrids):** present in codebase but **gated** behind an **hourly‑data track** (see below).

---

## Why hourly for deep learning (TFT)

Deep sequence models (TFT/Transformers) need **data density** to learn long context and avoid overfitting:

* **Daily data 2018→today**: \~2–3k rows total; after phase filtering and time‑based CV that’s **insufficient** per regime.
* **Hourly data**: **\~50–60k** points for the same horizon, which supports longer sequences, richer covariates and stable
  validation.
* **Compute**: a practical training budget is **6–8 hours** on a single modern GPU (≥16 GB VRAM). On CPU or light GPUs,
  reduce sequence length, model width, and/or search space.

**Conclusion:** on **daily** cadence, tree‑based models remain the pragmatic choice. **TFT is planned for hourly**, with
hardware‑appropriate knobs and early‑stopping rules.

---

## Methodology (bear regime)

* **Features:** 50+ technical indicators (MA/EMA, RSI, MACD, ATR, Bollinger, Donchian, ADX, etc.).
* **Signal policy:** thresholded expected‑return with hysteresis; volatility gating; simple regime filter.
* **Tuning:** Optuna with time‑aware CV and a robust objective (across splits).
* **Backtesting:** VectorBT with fees & slippage; held‑out **test split 2024–2025**.

---

## Results (ETH‑USD, Bear regime, 2024–2025)

Representative run (best Optuna trial on held‑out test split):

| Metric                  | Value        |
| ----------------------- | ------------ |
| **Sharpe (test)**       | **≈ 1.95**   |
| **Total Return (test)** | **≈ 24.29%** |
| **Max Drawdown (test)** | **≈ 20.17%** |
| **Trades (test)**       | **5**        |

**Baseline — Buy & Hold (same window):**

| Metric       | Value    |
| ------------ | -------- |
| Total Return | ≈ 3.25%  |
| Max Drawdown | ≈ 59.12% |
| Sharpe       | ≈ 1.06   |

> Results vary with CV splits, random seed, and fee/slippage assumptions. All artifacts (models, plots, predictions) are saved per run.

---

## Phase logic (deterministic)

```yaml
# configs/ETH-USD.yaml (excerpt)
base_window: 30          # min phase duration, days
slope_period: 7          # price delta window
thresholds:
  bull:  +0.02           # ≥ +2% in 7d
  bear:  -0.02           # ≤ -2% in 7d
# "sideways" when |slope| < 0.02 and volatility below a fixed cutoff
volatility_filter: 0.015 # >1.5% avg ATR -> classify separately
```

Rules are set **before training** (no look‑ahead) and reviewed per asset via YAML.

---

## Engineering highlights

* **Reproducible CLI & Makefile:** one‑command orchestration; positional asset guard; clear failure modes for unsupported assets.
* **Time‑aware CV:** walk‑forward style splits; robust objective to reduce variance across folds.
* **VectorBT accounting:** fees, slippage, and trade counts surfaced in the logs and tables.
* **Isolation:** per‑package Poetry envs (`core`, `tft`) to keep binary compatibility stable.
* **Artifacts:** models, predictions, plots versioned by run; easy to diff between trials.

---

## Project structure

```
trading-system-root/
├── src/
│   ├── tsroot/                 # main package & CLI
│   │   ├── cli.py              # orchestration (data → features → phases → ML)
│   │   └── ...
│   └── packages/
│       ├── core/               # data & features utilities
│       └── tft/                # TFT & hybrids (hourly track)
├── configs/                    # per-asset YAMLs (ETH-USD configured)
├── data/                       # raw/features/phases artifacts
├── models/                     # saved models & metadata
├── logs/                       # training & backtest logs
├── Makefile                    # one-command orchestration
└── README.md
```

---

## Installation

```bash
# 1) Clone
git clone https://github.com/NkvMax/trading-system.git
cd trading-system-root

# 2) Install Poetry
pipx install poetry  # or: pip install --user poetry

# 3) Create env & install deps
poetry install
```

---

## Quick start (ETH‑USD only)

```bash
# end-to-end: download → features → phase labels → train (bear)
make all ETH-USD

# or step-by-step
poetry run python -m tsroot.cli build-dataset ETH-USD --start 2018-01-01
poetry run python -m tsroot.cli make-features ETH-USD
poetry run python -m tsroot.cli market-phases ETH-USD
poetry run python -m tsroot.cli train-ml \
  --asset ETH-USD --phase bear_weak_fixed \
  --model xgb_model --task cls --horizon 3 \
  --trials 60 --jobs 1 --splits 4
```

If you pass an unsupported asset (e.g., `BTC-USD` without a config), the CLI **refuses** and prints the list of available assets.

---

## Roadmap

* Promote **hourly‑cadence TFT** once data/compute criteria are met (≥50k samples per asset; GPU ≥16 GB VRAM; ≤8h budget).
* Expand to additional assets via per‑asset configs and Makefile guards.
* Add reporting: per‑phase equity curves, turnover, cost attribution; drift checks and monitoring hooks.

---

## License

MIT — see `LICENSE`.

> © 2025 Nikolaev Maxim. Built with care; promotion gated by data & compute readiness.
