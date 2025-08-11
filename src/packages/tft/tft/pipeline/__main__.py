import argparse

from .config import Defaults
from .trainer import run


def _parse_args():
    p = argparse.ArgumentParser("tft.pipeline")
    p.add_argument("--model", default="xgb_model", type=str)
    p.add_argument("--task", default="cls", choices=["cls", "reg"])
    p.add_argument("--asset", default="ETH-USD", type=str)
    p.add_argument("--phase", dest="phase_hint", default="bear_weak_fixed", type=str)
    p.add_argument("--horizon", "-H", default=3, type=int)
    p.add_argument("--trials", default=60, type=int)
    p.add_argument("--jobs", default=1, type=int)
    p.add_argument("--splits", default=4, type=int)
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--timeout", default=None, type=int)
    return p.parse_args()


def main():
    a = _parse_args()
    cfg = Defaults(
        task=a.task,
        asset=a.asset,
        phase_hint=a.phase_hint,
        horizon=a.horizon,
        n_trials=a.trials,
        n_jobs=a.jobs,
        n_splits=a.splits,
        force_train=a.force_train,
        timeout_sec=a.timeout,
    )
    run(a.model, cfg)


if __name__ == "__main__":
    main()
