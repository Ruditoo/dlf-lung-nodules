"""Build the 2.5D planes cache once: data/cache/planes_96.npy (+ planes_96.csv with the lesion order).

Usage (from the project root):  python scripts/build_cache.py
Reads all 2,681 cubes (~4.5 GB) once, about 1–3 minutes; the cache itself is ~180 MB.
PL: Jednorazowe zbudowanie cache przekrojów 2.5D. Czyta wszystkie kostki raz (1–3 min); cache ma ~180 MB.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_planes_cache, find_cubes_dir, load_metadata  # noqa: E402


def main() -> None:
    # Build the cache in the order of lesions.csv.
    # PL: Budujemy cache w kolejności z lesions.csv.
    data_dir = ROOT / "data"
    meta = load_metadata(data_dir)
    out = data_dir / "cache" / "planes_96.npy"
    build_planes_cache(meta, find_cubes_dir(data_dir), out)
    print(f"Saved {out} for {len(meta)} lesions.")


if __name__ == "__main__":
    main()
