"""Train one experiment from a YAML config.

Usage (from the project root):
    python scripts/train.py --config configs/e4_2p5d_crop64.yaml            # all folds
    python scripts/train.py --config configs/e4_2p5d_crop64.yaml --folds 0  # one fold
    python scripts/train.py --config configs/e4_2p5d_crop64.yaml --fast_dev_run      # 1 batch smoke test
    python scripts/train.py --config configs/e4_2p5d_crop64.yaml --overfit_batches 1 # sanity check (lab 3)

PL: Trening jednego eksperymentu z pliku YAML (polecenia powyżej uruchamiamy z głównego folderu projektu).
"""

# comet_ml must be imported before torch / lightning (lab 5).
# PL: comet_ml trzeba zaimportować przed torch / lightning (lab 5).
try:
    import comet_ml  # noqa: F401
except ImportError:
    pass

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=r".*was called without a model.*")
warnings.filterwarnings("ignore", message=r".*isinstance\(treespec, LeafSpec\).*")

from src.train import load_config, run_experiment  # noqa: E402


def main() -> None:
    # Parse command-line options and start the experiment.
    # PL: Odczyt opcji z linii poleceń i start eksperymentu.
    parser = argparse.ArgumentParser(description="Train a nodule model with cross-validation.")
    parser.add_argument("--config", required=True, help="path to a YAML config in configs/")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="fold numbers to run (default: all)")
    parser.add_argument("--max_epochs", type=int, default=None, help="override max_epochs from the config")
    parser.add_argument("--fast_dev_run", action="store_true", help="run 1 batch of train/val as a smoke test")
    parser.add_argument("--overfit_batches", type=float, default=0.0, help="train on N batches only (sanity check)")
    parser.add_argument("--precision", default=None, help="override precision, e.g. 32-true or 16-mixed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_epochs is not None:
        cfg["max_epochs"] = args.max_epochs
    run_experiment(cfg, folds=args.folds, fast_dev_run=args.fast_dev_run, overfit_batches=args.overfit_batches,
                   precision=args.precision)


if __name__ == "__main__":
    main()
