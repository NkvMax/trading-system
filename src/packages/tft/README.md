# tft — Temporal Fusion Transformer package

Models, utilities, and an Optuna-driven pipeline for regime-aware crypto time-series forecasting.
Designed to be used either directly from this package or orchestrated from the repo-root CLI.

---

## What’s inside

* **pipeline/**

  * `config.py` — `Defaults` dataclass with training/search options
  * `trainer.py` — Optuna objective, CV, model training, logging, artifacts
  * *(optional)* `__main__.py` — CLI entrypoint to run `python -m tft.pipeline`
* **strategy/** — signals → VectorBT portfolio construction and backtest
* **(models/)** — XGBoost wrapper(s); TFT integration hooks if needed
* **(utils/)** — helpers for features/metrics/plots

Artifacts are written under this repo according to your `trainer.py` (typically `models/`, `logs/`, and predictions/plots near dataset files).

---

## Requirements

* **Python** 3.10
* **NumPy** `1.23.5` (pinned)
* **PyTorch** `1.13.1`
* **pandas** `1.5.3`
* **scikit-learn** `>=1.3,<1.4`  ← avoids NumPy ABI mismatch on macOS arm64
* **vectorbt** `^0.28.0`
* **xgboost** `^2.0.3`
* **Optuna** `2.10.1`

> If you see `ValueError: numpy.dtype size changed…` it means a compiled
> extension (e.g., scikit-learn) was built against a different NumPy.
> Use the **tft** package’s own venv and keep the versions above.

---

## Installation (package-local)

```bash
# from repo root
cd src/packages/tft
poetry install
poetry run python -c "import numpy, sklearn, xgboost; print('OK')"
```

---

## Datasets & configs

This package expects prebuilt features and per-asset phase files created by the repo-root tooling:

```
data/
  raw/ETH-USD.parquet
  features_full/ETH-USD.feather
  phases/
    ETH-USD_bear_weak_fixed.feather
    ...
configs/
  ETH-USD.yaml   # per-asset config (you decide what goes in there)
```

> For **new assets** (e.g., `BTC-USD`) you must add a matching config in
> `configs/<ASSET>.yaml` and generate features/phase files first.
> The pipeline will **refuse to run** if the config is missing.

---

## How to run

### A) Recommended: run from repo root via `tsroot` CLI

This keeps environments clean and calls the **tft** pipeline inside its own venv.

```bash
# Ensure repo root venv is active
poetry run python -m tsroot.cli train-ml \
  --asset ETH-USD --phase bear_weak_fixed \
  --model xgb_model --task cls --horizon 3 \
  --trials 60 --jobs 1 --splits 4
```

* Outputs: model (`xgb_model.joblib`), metrics in logs, predictions CSV, `price_vs_pred.png`.

### B) Direct module call (package venv)

If `tft/pipeline/__main__.py` is present, you can run:

```bash
cd src/packages/tft
poetry run python -m tft.pipeline \
  --model xgb_model \
  --task cls \
  --asset ETH-USD \
  --phase bear_weak_fixed \
  --horizon 3 \
  --trials 60 \
  --jobs 1 \
  --splits 4 \
  --timeout 3600 \
  --force-train
```

Same arguments as in (A). Use `--help` to list options.

---

## Makefile integration (repo root)

Common flows are scripted via the root `Makefile`:

```bash
# one-liner: data → features → phases → train
make all ASSET=ETH-USD START=2018-01-01 PHASE=bear_weak_fixed

# or positional:
make all ETH-USD

# sanity check
make doctor
```

If you pass an asset without a corresponding `configs/<ASSET>.yaml`, the
root CLI will show a list of available assets and refuse to proceed.

---

## Outputs

* **Model**: `xgb_model.joblib`
* **Predictions**: `pred_<ASSET>_<PHASE>_<MODEL>.csv`
* **Plot**: `price_vs_pred.png`
* **Console summary**: Optuna stats, validation Sharpe, backtest table

Example (test split):

| Metric                 | Value |
| ---------------------- | ----- |
| Sharpe (Test)          | 3.59  |
| Total Return (Test, %) | 33.87 |
| Max Drawdown (Test, %) | 13.33 |
| Trades (Test)          | 8     |

> Interpretation: the regime-aware model outperformed Buy\&Hold during the same
> period with higher risk-adjusted returns and lower drawdown.

---

## Troubleshooting

* **“No module named `tft.pipeline.__main__`”**
  Ensure `tft/pipeline/__main__.py` exists (simple argparse wrapper calling `trainer.run`).

* **NumPy / scikit-learn ABI error**
  You ran the pipeline in the **wrong venv**. Always invoke via the root CLI (`train-ml`)
  which uses `poetry -C src/packages/tft run …`, or `cd src/packages/tft && poetry run …`.
  Keep `numpy==1.23.5` and `scikit-learn>=1.3,<1.4`.

* **Missing config for asset**
  Add `configs/<ASSET>.yaml` and rebuild `features` & `phases` before training.
  The tooling will list available assets and refuse to run otherwise.

---

## Roadmap

* Full TFT training path (Lightning) alongside XGB baselines
* Multi-phase blending / stacking
* Walk-forward automation across rolling windows
* Multi-asset batch runs with asset-specific configs

---
