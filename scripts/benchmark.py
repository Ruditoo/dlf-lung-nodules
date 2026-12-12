"""Measure seconds per epoch and peak GPU memory of several configs on THIS machine (for cost comparisons).

Usage (from the project root):
    python scripts/benchmark.py configs/e4_2p5d_crop32.yaml configs/e5_2p5d_scratch_crop32.yaml configs/e5_3d_scratch_crop32.yaml
Writes/updates results/benchmark.csv. Takes about 1–3 minutes per config.
PL: Mierzy sekundy na epokę i szczytową pamięć GPU kilku konfiguracji na TYM komputerze (do porównania kosztów).
"""

try:
    import comet_ml  # noqa: F401
except ImportError:
    pass

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from src.train import benchmark, load_config  # noqa: E402


def main() -> None:
    # Benchmark every config given on the command line and merge the results into results/benchmark.csv.
    # PL: Mierzymy każdą podaną konfigurację i dopisujemy wyniki do results/benchmark.csv.
    rows = [benchmark(load_config(path)) for path in sys.argv[1:]]
    out = ROOT / "results" / "benchmark.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[~old["experiment"].isin(new["experiment"])], new], ignore_index=True)
    new.to_csv(out, index=False)
    print(new.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
