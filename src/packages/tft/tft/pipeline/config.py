# -*- coding: utf-8 -*-
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class Defaults:
    task: str = "cls"  # "cls" | "reg"
    asset: str = "ETH-USD"
    phase_hint: str = "bear_weak_fixed"
    horizon: int = 3
    test_split: tuple = (0.60, 0.20, 0.20)
    force_train: bool = False

    # optuna
    use_optuna: bool = True
    n_trials: int = 60
    timeout_sec: int | None = None
    n_jobs: int = 1

    # wfcv
    n_splits: int = 4
    seed: int = 42


def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "data" / "regimes").exists():
            return p
    raise FileNotFoundError("Can't find data/regimes/ from current working dir")


def resolve_phase_file(asset: str, phase_hint: str, root: Path) -> Path:
    exact = root / f"{asset}_{phase_hint}.feather"
    if exact.exists():
        print(f"[DATA] using: {exact.name}")
        return exact
    hits = sorted(root.glob(f"{asset}_{phase_hint}*.feather")) or sorted(
        root.glob(f"{asset}_*{phase_hint}*.feather")
    )
    if not hits:
        avail = "\n  - " + "\n  - ".join(
            sorted(p.name for p in root.glob(f"{asset}_*.feather"))
        )
        raise FileNotFoundError(f"No file for '{phase_hint}'. Available:{avail}")
    print(f"[DATA] using: {hits[0].name}")
    return hits[0]


def make_run_dirs(project_root: Path, model: str, asset: str, phase: str) -> dict:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = project_root / "models" / "runs" / f"{stamp}_{model}_{asset}_{phase}"
    paths = {
        "run": run_dir,
        "artifacts": run_dir / "artifacts",
        "predictions": run_dir / "predictions",
        "plots": run_dir / "plots",
        "logs": run_dir / "logs",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def save_json(obj: dict, path: Path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
