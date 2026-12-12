"""Build the 2.5D planes cache once: data/cache/planes_96.npy (+ planes_96.csv with the lesion order).

Usage (from the project root):  python scripts/build_cache.py            (2.5D planes)
                                python scripts/build_cache.py --mode 3d  (3D crops, data/cache/crops3d_40.npy, ~340 MB)
Reads all 2,681 cubes (~4.5 GB) once, about 1–3 minutes; the cache itself is ~180 MB.
PL: Jednorazowe zbudowanie cache przekrojów 2.5D. Czyta wszystkie kostki raz (1–3 min); cache ma ~180 MB.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402

from src.data import build_crops3d_cache, build_planes_cache, find_cubes_dir, load_metadata  # noqa: E402


def main() -> None:
    # Build the requested cache in the order of lesions.csv: 2.5D planes (default) or 3D crops (--mode 3d).
    # PL: Budujemy wybrany cache w kolejności z lesions.csv: przekroje 2.5D (domyślnie) albo wycinki 3D (--mode 3d).
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["2.5d", "3d"], default="2.5d")
    args = parser.parse_args()
    data_dir = ROOT / "data"
    meta = load_metadata(data_dir)
    if args.mode == "2.5d":
        out = data_dir / "cache" / "planes_96.npy"
        build_planes_cache(meta, find_cubes_dir(data_dir), out)
    else:
        out = data_dir / "cache" / "crops3d_40.npy"
        build_crops3d_cache(meta, find_cubes_dir(data_dir), out)
    print(f"Saved {out} for {len(meta)} lesions.")


if __name__ == "__main__":
    main()
