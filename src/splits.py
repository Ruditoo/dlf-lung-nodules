"""Patient-level data splitting: held-out test set + cross-validation folds.

Every split is made by PATIENT (all lesions of a patient go to the same part) to avoid leakage,
and stratified by the rounded mean malignancy rating so that every part has a similar label mix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def strat_label(df: pd.DataFrame) -> np.ndarray:
    """Stratification label: mean malignancy rounded half-up to 1..5.

    PL: Etykieta do stratyfikacji: średnia ocena złośliwości zaokrąglona (0.5 w górę) do 1..5.
    """
    return np.floor(df["mal_mean"].to_numpy() + 0.5).astype(int)


def make_test_split(df: pd.DataFrame, test_frac: float = 0.15, seed: int = 42) -> pd.DataFrame:
    """Hold out ~test_frac of PATIENTS as the test set; return lesion_id, patient, split ('dev'/'test').

    StratifiedGroupKFold with n_splits = round(1 / test_frac) is used and its first fold becomes the test set,
    which keeps patients together and the label mix balanced.
    PL: Odkłada ok. test_frac PACJENTÓW jako zbiór testowy. Używamy StratifiedGroupKFold z
    PL: n_splits = round(1 / test_frac); pierwszy fold to test (pacjenci razem, proporcje ocen zachowane).
    """
    n_splits = int(round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(df, strat_label(df), groups=df["patient"]))
    out = df[["lesion_id", "patient"]].copy()
    out["split"] = "dev"
    out.iloc[test_idx, out.columns.get_loc("split")] = "test"
    return out


def make_cv_folds(dev: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame:
    """Assign every development lesion to one of n_splits patient-level, stratified folds.

    PL: Przypisuje każdą zmianę ze zbioru deweloperskiego do jednego z n_splits foldów (po pacjencie, ze stratyfikacją).
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(dev), -1, dtype=int)
    for k, (_, val_idx) in enumerate(sgkf.split(dev, strat_label(dev), groups=dev["patient"])):
        fold[val_idx] = k
    out = dev[["lesion_id", "patient"]].copy()
    out["fold"] = fold
    return out


def check_no_patient_overlap(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Raise an error if any patient appears in both tables (leakage check).

    PL: Zgłasza błąd, jeśli jakiś pacjent jest w obu tabelach (kontrola wycieku danych).
    """
    common = set(a["patient"]) & set(b["patient"])
    if common:
        raise ValueError(f"Patient leakage: {len(common)} patients in both parts, e.g. {sorted(common)[:3]}")


def check_folds(folds: pd.DataFrame) -> None:
    """Check that every lesion has a fold and that no patient is split across folds.

    PL: Sprawdza, czy każda zmiana ma fold i czy żaden pacjent nie jest rozdzielony między foldy.
    """
    assert (folds["fold"] >= 0).all(), "Some lesions have no fold."
    per_patient = folds.groupby("patient")["fold"].nunique()
    assert (per_patient == 1).all(), "A patient appears in more than one fold."


def save_split(table: pd.DataFrame, path: str | Path) -> None:
    """Save a split table as CSV (creates the folder if needed).

    PL: Zapisuje tabelę podziału do CSV (tworzy folder, jeśli trzeba).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
