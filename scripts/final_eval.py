"""Single, final evaluation on the held-out test set (Stage 5).

Usage (from the project root):
    python scripts/final_eval.py --baselines                                         # B0-B2 refitted on dev
    python scripts/final_eval.py --config configs/e5_2p5d_scratch_crop32.yaml        # 5 CV models + ensemble
    python scripts/final_eval.py --config configs/e5_2p5d_scratch_crop32.yaml --full # + retrain on all dev

PL: Jednorazowa ocena na zbiorze testowym (polecenia uruchamiamy z głównego folderu projektu).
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
warnings.filterwarnings("ignore", message=r".*isinstance\(treespec, LeafSpec\).*")

from src.final_eval import test_baselines, test_with_cv_models, train_full_dev  # noqa: E402
from src.train import load_config  # noqa: E402


def main() -> None:
    # Parse options and run the requested parts of the test evaluation.
    # PL: Odczyt opcji i uruchomienie wybranych części oceny testowej.
    parser = argparse.ArgumentParser(description="Final evaluation on the held-out test set.")
    parser.add_argument("--config", nargs="*", default=[], help="configs whose CV models predict the test set")
    parser.add_argument("--full", action="store_true", help="also retrain one model on the whole development set")
    parser.add_argument("--baselines", action="store_true", help="refit B0-B2 on dev and predict the test set")
    parser.add_argument("--precision", default=None, help="override precision for --full, e.g. 32-true")
    args = parser.parse_args()

    if args.baselines:
        test_baselines()
    for path in args.config:
        cfg = load_config(path)
        test_with_cv_models(cfg)
        if args.full:
            train_full_dev(cfg, precision=args.precision)


if __name__ == "__main__":
    main()
