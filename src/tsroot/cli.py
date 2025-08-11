from __future__ import annotations

import glob
import os
import subprocess
from pathlib import Path
from typing import List

import typer

app = typer.Typer(help="End-to-end pipeline runner")

# paths / helpers
BASE = Path(__file__).resolve().parents[2]
SRC = BASE / "src"


def _run(cmd: List[str], rel_cwd: str = "src") -> None:
    """
    Helper: spawn subprocess with PYTHONPATH set to our src/
    so that all `packages.*` imports resolve correctly.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC}:{env.get('PYTHONPATH', '')}"
    subprocess.run(cmd, cwd=BASE / rel_cwd, env=env, check=True)


def _existing_phases(asset: str) -> list[str]:
    """
    Helper: detect which market phases have both:
      1) a saved TFT checkpoint under models/tft/{asset}_<phase>.pt
      2) a fixed regime file under data/regimes/{asset}_<phase>_fixed.feather

    Raises if none found (i.e. run market-phases + train-tft first).
    """
    model_phases = {
        Path(p).stem.replace(f"{asset}_", "", 1)
        for p in glob.glob(str(BASE / f"models/tft/{asset}_*.pt"))
    }
    data_phases = {
        Path(p).stem.replace(f"{asset}_", "", 1).replace("_fixed", "", 1)
        for p in glob.glob(str(BASE / f"data/regimes/{asset}_*_fixed.feather"))
    }
    common = sorted(model_phases & data_phases)
    if not common:
        raise RuntimeError(
            f"No matching phases for {asset}. Run market-phases + train-tft first."
        )
    return common


# data stage
@app.command("build-dataset")
def build_dataset(
    symbol: str = typer.Argument(..., help="Ticker, e.g. BTC-USD"),
    start: str = typer.Option("2018-01-01", help="YYYY-MM-DD"),
) -> None:
    """
    CLI: download raw price data for <symbol> since <start>,
    and save to data/raw via core.data_preprocessing.pipelines.
    """
    _run(
        [
            "poetry",
            "run",
            "python",
            "-m",
            "packages.core.core.data_preprocessing.pipelines",
            symbol,
            "--start",
            start,
        ]
    )


@app.command("make-features")
def make_features(
    asset: str = typer.Argument(..., help="Ticker, e.g. BTC-USD"),
    src: Path = typer.Option(Path("data/raw")),
    out: Path = typer.Option(Path("data/features_full")),
) -> None:
    """
    CLI: generate ~50 technical indicators for <asset>,
    reading from <src> and writing to <out>.
    """
    _run(
        [
            "poetry",
            "run",
            "python",
            "-m",
            "packages.core.core.feature_engineering.make_features",
            asset,
            "--src",
            str((BASE / src).resolve()),
            "--out",
            str((BASE / out).resolve()),
        ]
    )


@app.command("market-phases")
def market_phases(asset: str = typer.Argument(...)) -> None:
    """
    CLI: label each day of <asset> as one of 5 regimes
    using the core.market_phases.pipeline module.
    """
    _run(
        [
            "poetry",
            "run",
            "python",
            "-m",
            "packages.core.core.market_phases.pipeline",
            asset,
        ]
    )


# training
@app.command("train-tft")
def train_tft(
    asset: str = typer.Argument(...),
    epochs: int = typer.Option(20),
    gpu: bool = typer.Option(False),
) -> None:
    """
    CLI: train TFT model on <asset> for <epochs>.
    Pass --gpu to enable GPU training.
    """
    _run(
        [
            "poetry",
            "run",
            "tft-train",
            asset,
            "--epochs",
            str(epochs),
            *(["--gpu"] if gpu else []),
        ],
        rel_cwd="src/packages/tft",
    )


@app.command("train-all")
def train_all(
    asset: str = typer.Argument(...),
    epochs: int = typer.Option(30),
) -> None:
    """
    CLI: train all phase-specific TFT models for <asset>
    (delegates to tft-train-all script).
    """
    _run(
        ["poetry", "run", "tft-train-all", asset, "--epochs", str(epochs)],
        rel_cwd="src/packages/tft",
    )


# back-tests
@app.command("backtest-tft")
def backtest_tft(
    asset: str = typer.Argument(...),
    phase: str | None = typer.Option(None),
    threshold: float = typer.Option(0.005),
) -> None:
    """
    CLI: for each (or a single) <phase>, run vectorbt backtest
    on the TFT model using threshold filter.
    """
    phases = [phase] if phase else _existing_phases(asset)
    for ph in phases:
        print(f"\n=== Back-test phase: {ph} ===")
        try:
            _run(
                [
                    "poetry",
                    "run",
                    "python",
                    "-m",
                    "tft.backtesting.vbt_backtest",
                    asset,
                    "--phase",
                    ph,
                    "--threshold",
                    str(threshold),
                ],
                rel_cwd="src/packages/tft",
            )
        except Exception as exc:
            print(f"skipped {ph}: {exc}")


@app.command("batch-backtest-tft")
def batch_backtest_tft(
    asset: str = typer.Argument(...),
    threshold: float = typer.Option(0.005),
) -> None:
    """
    CLI: run backtests for all existing phases,
    collect stats into a Pandas summary and print.
    """
    import pandas as pd

    from packages.tft.tft.backtesting.vbt_backtest import run_vbt_backtest_for_phase

    results = {}
    for ph in _existing_phases(asset):
        print(f"\n=== Back-test phase: {ph} ===")
        try:
            res = run_vbt_backtest_for_phase(asset, ph, threshold)
            print(res["stats"])
            results[ph] = res
        except Exception as exc:
            print(f"skipped {ph}: {exc}")

    if results:
        summary = pd.concat([r["stats"].iloc[[0]] for r in results.values()])
        print("\n====== SUMMARY ======")
        print(summary.to_string())


@app.command("train-ml")
def train_ml(
    model: str = typer.Option(
        "xgb_model", help="Model name from tft.pipeline (e.g., xgb_model)"
    ),
    task: str = typer.Option("cls", help="Task type: cls or reg"),
    asset: str = typer.Option("ETH-USD", help="Ticker/asset"),
    phase: str = typer.Option("bear_weak_fixed", help="Market phase hint (phase_hint)"),
    horizon: int = typer.Option(3, help="Forecast horizon, in days"),
    trials: int = typer.Option(60, help="Number of Optuna trials"),
    jobs: int = typer.Option(1, help="Number of parallel Optuna jobs (n_jobs)"),
    splits: int = typer.Option(4, help="Number of splits in CV"),
    force_train: bool = typer.Option(
        False, help="Ignore cache/checkpoints and retrain"
    ),
    timeout: int | None = typer.Option(None, help="Timeout in seconds (or None)"),
    tft_dir_override: str | None = typer.Option(
        None,
        "--tft-dir",
        help="Path to packages/tft directory (default: <repo>/src/packages/tft)",
    ),
):
    """
    Launches training in the `packages/tft` package using its own virtual environment.
    If `tft.pipeline` has no __main__.py, falls back to a safe `-c` execution mode.
    """
    import os
    import platform
    import subprocess
    from pathlib import Path

    # Locate tft package directory
    if tft_dir_override:
        tft_dir = Path(tft_dir_override).resolve()
    else:
        src_dir = Path(__file__).resolve().parents[1]  # .../src
        tft_dir = src_dir / "packages" / "tft"

    if not tft_dir.exists():
        typer.secho(
            f"[train-ml] tft directory not found: {tft_dir}", fg=typer.colors.RED
        )
        raise typer.Exit(code=2)

    # Ensure a separate venv inside tft (.venv)
    py_rel = "Scripts/python.exe" if platform.system() == "Windows" else "bin/python"
    python_exe = tft_dir / ".venv" / py_rel

    if not python_exe.exists():
        typer.secho(
            f"[train-ml] .venv for tft not found, creating...", fg=typer.colors.YELLOW
        )
        env = os.environ.copy()
        env["POETRY_VIRTUALENVS_IN_PROJECT"] = "true"
        # Install only the main dependencies for the tft package
        subprocess.run(
            ["poetry", "-C", str(tft_dir), "install", "--no-interaction"],
            check=True,
            env=env,
        )
        if not python_exe.exists():
            typer.secho(
                f"[train-ml] Failed to create tft's own venv: {python_exe} is missing.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=2)

    typer.secho(f"[train-ml] ▶ VENV: {tft_dir / '.venv'}", fg=typer.colors.CYAN)
    typer.secho(f"[train-ml] ▶ PY  : {python_exe}", fg=typer.colors.CYAN)
    typer.secho(f"[train-ml] ▶ CWD : {tft_dir}", fg=typer.colors.CYAN)

    # Main command: -m tft.pipeline if __main__.py exists
    has_main = (tft_dir / "tft" / "pipeline" / "__main__.py").exists()
    if has_main:
        cmd = [
            str(python_exe),
            "-m",
            "tft.pipeline",
            "--model",
            model,
            "--task",
            task,
            "--asset",
            asset,
            "--phase",
            phase,
            "--horizon",
            str(horizon),
            "--trials",
            str(trials),
            "--jobs",
            str(jobs),
            "--splits",
            str(splits),
        ]
        if force_train:
            cmd.append("--force-train")
        if timeout is not None:
            cmd += ["--timeout", str(timeout)]
    else:
        # Fallback: one-off run without __main__.py
        pycode = (
            "from tft.pipeline.config import Defaults; "
            "from tft.pipeline.trainer import run as _run; "
            f"cfg=Defaults(task='{task}',asset='{asset}',phase_hint='{phase}',"
            f"horizon={horizon},n_trials={trials},n_jobs={jobs},n_splits={splits},"
            f"force_train={str(force_train)},timeout_sec={str(timeout) if timeout is not None else 'None'}); "
            f"_run('{model}', cfg)"
        )
        cmd = [str(python_exe), "-c", pycode]

    # Execute
    try:
        subprocess.run(cmd, cwd=tft_dir, check=True)
    except subprocess.CalledProcessError as e:
        typer.secho(
            f"[train-ml] tft process exited with code {e.returncode}",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=e.returncode)


if __name__ == "__main__":
    app()
