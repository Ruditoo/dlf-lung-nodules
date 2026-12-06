"""Data loading and label preparation for the LIDC-IDRI nodule cubes.

Stage 1 (EDA) uses only the metadata part of this module. Dataset classes,
HU windowing, augmentations and the LightningDataModule are added in later stages.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# PL: Stałe
# ---------------------------------------------------------------------------

# Valid rating range for every per-reader vote column (from lesions.txt / the spec).
# Values outside the range (e.g. the stray 0 and 5 in the archive) are treated as missing.
# PL: Poprawny zakres ocen dla każdej kolumny z głosami. Wartości spoza zakresu
# PL: (np. pojedyncze 0 i 5 w archiwum) traktujemy jako brak oceny.
VOTE_COLUMNS: dict[str, tuple[int, int]] = {
    "malignancy": (1, 5),
    "subtlety": (1, 5),
    "calcification": (1, 6),
    "sphericity": (1, 5),
    "margin": (1, 5),
    "lobulation": (1, 5),
    "spiculation": (1, 5),
    "texture": (1, 5),
    "internal_structure": (1, 4),
}

# Morphological attributes used as appearance descriptors (ordinal 1-5 scales).
# Calcification (categorical 1-6) and internal structure are handled separately.
# PL: Cechy morfologiczne na skalach porządkowych 1-5. Calcification (kategorie 1-6)
# PL: i internal structure traktujemy osobno.
ORDINAL_ATTRIBUTES: list[str] = [
    "subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture",
]

# Indeterminate interval of the mean malignancy rating (spec, Figure 5).
# PL: Przedział "niejednoznaczny" średniej oceny złośliwości (specyfikacja, rys. 5).
AMBIGUOUS_RANGE: tuple[float, float] = (2.5, 3.5)


# ---------------------------------------------------------------------------
# Paths
# PL: Ścieżki
# ---------------------------------------------------------------------------

def find_cubes_dir(data_dir: str | Path) -> Path:
    """Return the folder holding the .npy cubes: data/cubes/ if it exists, else data/.

    PL: Zwraca folder z kostkami .npy: data/cubes/, jeśli istnieje, w przeciwnym razie data/.
    """
    data_dir = Path(data_dir)
    cubes_subdir = data_dir / "cubes"
    # Prefer the layout from the specification, fall back to cubes stored directly in data/.
    # PL: Najpierw układ ze specyfikacji, potem kostki leżące bezpośrednio w data/.
    if cubes_subdir.is_dir() and any(cubes_subdir.glob("*.npy")):
        return cubes_subdir
    return data_dir


# ---------------------------------------------------------------------------
# Vote parsing
# PL: Parsowanie głosów
# ---------------------------------------------------------------------------

def parse_votes(text: object, valid_range: tuple[int, int]) -> list[int]:
    """Turn a '2;3;4;4' string into a list of ints, dropping out-of-range values.

    PL: Zamienia tekst '2;3;4;4' na listę liczb, pomijając wartości spoza zakresu.
    """
    # Missing cell -> no votes.
    # PL: Pusta komórka -> brak głosów.
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    low, high = valid_range
    votes = [int(v) for v in str(text).split(";") if v.strip() != ""]
    return [v for v in votes if low <= v <= high]


def count_invalid_votes(text: object, valid_range: tuple[int, int]) -> int:
    """Count how many votes in a '2;3;4' string fall outside the valid range.

    PL: Liczy, ile głosów w tekście wypada poza poprawnym zakresem.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return 0
    low, high = valid_range
    votes = [int(v) for v in str(text).split(";") if v.strip() != ""]
    return sum(not (low <= v <= high) for v in votes)


def _vote_summary(votes: list[int], n_levels: int = 5) -> dict[str, float]:
    """Summary statistics of one lesion's votes: count, mean, median, std, range, distribution.

    PL: Statystyki głosów jednej zmiany: liczba, średnia, mediana, odch. std., rozstęp, rozkład.
    """
    if len(votes) == 0:
        out = {"n": 0, "mean": np.nan, "median": np.nan, "std": np.nan, "range": np.nan}
        out.update({f"p{k}": np.nan for k in range(1, n_levels + 1)})
        return out
    arr = np.asarray(votes, dtype=float)
    out = {
        "n": len(votes),
        "mean": arr.mean(),
        "median": float(np.median(arr)),
        "std": arr.std(ddof=0),          # population std; 0 for a single reader / PL: 0 dla jednego czytającego
        "range": arr.max() - arr.min(),  # max - min, as in the spec / PL: jak w specyfikacji
    }
    # Empirical vote distribution (fraction of readers choosing each level) = soft label.
    # PL: Empiryczny rozkład głosów (odsetek czytających wybierających daną ocenę) = soft label.
    for k in range(1, n_levels + 1):
        out[f"p{k}"] = float(np.mean(arr == k))
    return out


# ---------------------------------------------------------------------------
# Main loader
# PL: Główna funkcja wczytująca
# ---------------------------------------------------------------------------

def load_metadata(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load lesions.csv + cubes.csv and add derived label / subgroup columns.

    Added columns:
      mal_votes, mal_n, mal_mean, mal_median, mal_std, mal_range, mal_p1..mal_p5,
      <attr>_mean for every ordinal attribute, calc_mode, calc_absent_frac,
      n_invalid_votes, is_ambiguous, crosses_boundary, naive_label,
      is_padded, pad_max_mm, slice_group, lesions_per_patient, scans_per_patient.

    PL: Wczytuje lesions.csv i cubes.csv i dodaje kolumny pochodne (etykiety, podgrupy).
    """
    data_dir = Path(data_dir)
    lesions = pd.read_csv(data_dir / "lesions.csv")
    cubes = pd.read_csv(data_dir / "cubes.csv")

    # 1. Merge the cube record (padding, HU bounds); both tables have one row per lesion.
    # PL: 1. Dołączamy dane kostek (padding, zakres HU); obie tabele mają po jednym wierszu na zmianę.
    cube_cols = ["lesion_id", "pad_z_low_mm", "pad_z_high_mm", "pad_in_plane_mm", "hu_min", "hu_max"]
    df = lesions.merge(cubes[cube_cols], on="lesion_id", how="left", validate="one_to_one")

    # 2. Count out-of-range votes across all vote columns (data-quality check).
    # PL: 2. Liczymy głosy spoza zakresu we wszystkich kolumnach (kontrola jakości danych).
    df["n_invalid_votes"] = 0
    for attr, valid in VOTE_COLUMNS.items():
        df["n_invalid_votes"] += df[f"{attr}_votes"].apply(count_invalid_votes, valid_range=valid)

    # 3. Malignancy: parsed votes + summary statistics + soft-label distribution.
    # PL: 3. Złośliwość: sparsowane głosy, statystyki i rozkład głosów (soft label).
    df["mal_votes"] = df["malignancy_votes"].apply(parse_votes, valid_range=VOTE_COLUMNS["malignancy"])
    mal_stats = pd.DataFrame(df["mal_votes"].apply(_vote_summary).tolist(), index=df.index)
    df = pd.concat([df, mal_stats.add_prefix("mal_")], axis=1)

    # 4. Mean rating of each ordinal morphological attribute.
    # PL: 4. Średnia ocena każdej porządkowej cechy morfologicznej.
    for attr in ORDINAL_ATTRIBUTES:
        votes = df[f"{attr}_votes"].apply(parse_votes, valid_range=VOTE_COLUMNS[attr])
        df[f"{attr}_mean"] = votes.apply(lambda v: np.mean(v) if len(v) else np.nan)

    # 5. Calcification is categorical: most common category and fraction of "absent" (6) votes.
    # PL: 5. Calcification jest kategoryczna: najczęstsza kategoria i odsetek głosów "brak" (6).
    calc = df["calcification_votes"].apply(parse_votes, valid_range=VOTE_COLUMNS["calcification"])
    df["calc_mode"] = calc.apply(lambda v: pd.Series(v).mode().min() if len(v) else np.nan)
    df["calc_absent_frac"] = calc.apply(lambda v: np.mean(np.array(v) == 6) if len(v) else np.nan)

    # 6. Subgroups used throughout the project.
    # PL: 6. Podgrupy używane w całym projekcie.
    low, high = AMBIGUOUS_RANGE
    df["is_ambiguous"] = df["mal_mean"].between(low, high)
    # At least one reader below 3 and one above 3: readers disagree on the benign/malignant side.
    # PL: Co najmniej jeden głos < 3 i jeden > 3: czytający nie zgadzają się co do strony (łagodna/złośliwa).
    df["crosses_boundary"] = df["mal_votes"].apply(lambda v: min(v) < 3 < max(v) if len(v) else False)
    # Naive literature label: mean < 3 -> benign (0), mean > 3 -> malignant (1), mean == 3 -> dropped (NaN).
    # PL: "Naiwna" etykieta z literatury: średnia < 3 -> 0, > 3 -> 1, równa 3 -> odrzucona (NaN).
    df["naive_label"] = np.select(
        [df["mal_mean"] < 3, df["mal_mean"] > 3], [0.0, 1.0], default=np.nan
    )

    # 7. Padding and acquisition subgroups.
    # PL: 7. Podgrupy paddingu i akwizycji.
    pad_cols = ["pad_z_low_mm", "pad_z_high_mm", "pad_in_plane_mm"]
    df["pad_max_mm"] = df[pad_cols].max(axis=1)
    df["is_padded"] = df["pad_max_mm"] > 0
    df["slice_group"] = np.where(df["thin_slices"] == 1, "thin", "thick")

    # 8. Patient structure (needed to justify patient-level splitting).
    # PL: 8. Struktura pacjentów (uzasadnienie podziału po pacjencie).
    df["lesions_per_patient"] = df.groupby("patient")["lesion_id"].transform("count")
    df["scans_per_patient"] = df.groupby("patient")["scan_id"].transform("nunique")

    return df
