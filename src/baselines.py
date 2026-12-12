"""Non-neural baselines (B0–B2) and a cross-validation runner that writes prediction tables.

B0 trivial  : always the training mean rating / training malignant fraction.
B1 diameter : linear + logistic regression on log(diameter) only (shortcut test).
B2 features : acquisition metadata + lesion size + simple HU statistics of the cube centre,
              with either a linear model (B2-lin) or gradient boosting (B2-gb).
Every baseline outputs pred_mean (1–5 scale) and prob_malignant, the format read by src/evaluate.py.

PL: Baseline'y bez sieci (B0–B2) i funkcja walidacji krzyżowej zapisująca tabele predykcji.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Features
# PL: Cechy
# ---------------------------------------------------------------------------

# Features available WITHOUT reader votes. Diameter and area come from reader outlines,
# which is exactly why diameter is treated as a potential shortcut.
# Vote-derived columns (subtlety, texture, n_readers, ...) are deliberately excluded: a deployed model would not have them.
# PL: Cechy dostępne BEZ głosów lekarzy. Średnica i pole pochodzą z obrysów lekarzy – stąd traktujemy je jako możliwy skrót.
# PL: Kolumn pochodzących z ocen (subtlety, texture, n_readers, ...) celowo nie używamy – model w praktyce by ich nie miał.
METADATA_FEATURES: list[str] = [
    "log_diameter", "n_slices", "max_area_mm2", "slice_thickness_mm", "slice_spacing_mm",
    "pixel_spacing_mm", "thin_slices", "pad_max_mm",
]
HU_FEATURES: list[str] = [
    "hu_mean_r2", "hu_mean_r4", "hu_mean_r8", "hu_std_r8", "hu_max_r4",
    "solid_frac_r8", "calc_frac_r8", "solid_frac_r16",
]


def add_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived metadata features (log diameter, largest outline area).

    PL: Dodaje cechy pochodne z metadanych (logarytm średnicy, największe pole obrysu).
    """
    out = df.copy()
    out["log_diameter"] = np.log(out["diameter_mm"])
    out["max_area_mm2"] = out["area_per_slice_mm2"].astype(str).apply(
        lambda s: max(float(v) for v in s.split(";") if v.strip() != "")
    )
    return out


def cube_hu_features(cube: np.ndarray) -> dict[str, float]:
    """Simple HU statistics of boxes around the cube centre (radius r in mm = voxels).

    solid_frac = fraction of voxels denser than -400 HU (solid tissue), calc_frac = above +200 HU (calcium).
    PL: Proste statystyki HU w sześcianach wokół środka kostki (promień r w mm = woksele).
    PL: solid_frac = odsetek wokseli gęstszych niż -400 HU (tkanka lita), calc_frac = powyżej +200 HU (wapń).
    """
    c = 48

    def box(r: int) -> np.ndarray:
        # Central box of side 2r voxels.
        # PL: Środkowy sześcian o boku 2r wokseli.
        return cube[c - r:c + r, c - r:c + r, c - r:c + r].astype(np.float32)

    b2, b4, b8, b16 = box(2), box(4), box(8), box(16)
    return {
        "hu_mean_r2": b2.mean(), "hu_mean_r4": b4.mean(), "hu_mean_r8": b8.mean(),
        "hu_std_r8": b8.std(), "hu_max_r4": b4.max(),
        "solid_frac_r8": (b8 > -400).mean(), "calc_frac_r8": (b8 > 200).mean(),
        "solid_frac_r16": (b16 > -400).mean(),
    }


def load_or_compute_hu_features(df: pd.DataFrame, cubes_dir: str | Path, cache_path: str | Path) -> pd.DataFrame:
    """Return HU features for every lesion; computed once (reads all cubes) and cached as CSV.

    Lesions whose cube file is missing get NaN features.
    PL: Zwraca cechy HU dla każdej zmiany; liczone raz (czyta wszystkie kostki) i zapisywane do CSV.
    PL: Zmiany bez pliku kostki dostają NaN.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if set(df["lesion_id"]) <= set(cached["lesion_id"]) and cached[HU_FEATURES].notna().all().all():
            return cached
    rows = []
    for lesion_id, cube_file in tqdm(zip(df["lesion_id"], df["cube_file"]), total=len(df), desc="HU features"):
        path = Path(cubes_dir) / cube_file
        feats = cube_hu_features(np.load(path)) if path.exists() else {f: np.nan for f in HU_FEATURES}
        rows.append({"lesion_id": lesion_id, **feats})
    out = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False)
    return out


# ---------------------------------------------------------------------------
# Baseline models
# PL: Modele bazowe
# ---------------------------------------------------------------------------
# Each baseline is a function (train_df, val_df) -> DataFrame[lesion_id, pred_mean, prob_malignant].
# The regression part is fitted on ALL training lesions (target: mean rating, including 3s);
# the classification part only on training lesions with a naive label (mean != 3), as in the literature.
# PL: Każdy baseline to funkcja (train_df, val_df) -> tabela predykcji. Część regresyjna uczy się na WSZYSTKICH
# PL: zmianach treningowych (cel: średnia ocena, łącznie z trójkami); część klasyfikacyjna tylko na zmianach
# PL: z etykietą naiwną (średnia != 3), jak w literaturze.

def _fit_predict(train: pd.DataFrame, val: pd.DataFrame, features: list[str], reg, clf) -> pd.DataFrame:
    """Fit a regressor (mean rating) and a classifier (malignant vs benign) on `features`, predict for val.

    PL: Uczy regresor (średnia ocena) i klasyfikator (złośliwa vs łagodna) na `features`, przewiduje dla val.
    """
    reg.fit(train[features], train["mal_mean"])
    binary = train.dropna(subset=["naive_label"])
    clf.fit(binary[features], binary["naive_label"].astype(int))
    return pd.DataFrame({
        "lesion_id": val["lesion_id"].to_numpy(),
        "pred_mean": np.clip(reg.predict(val[features]), 1, 5),   # keep on the 1-5 scale / PL: zostajemy na skali 1-5
        "prob_malignant": clf.predict_proba(val[features])[:, 1],
    })


def b0_trivial(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """B0: predict the training mean rating and the training malignant fraction for everyone.

    PL: B0: dla każdej zmiany przewiduje średnią ocenę i odsetek złośliwych ze zbioru treningowego.
    """
    return pd.DataFrame({
        "lesion_id": val["lesion_id"].to_numpy(),
        "pred_mean": train["mal_mean"].mean(),
        "prob_malignant": train["naive_label"].mean(),   # NaN (mean = 3) are skipped by pandas / PL: NaN są pomijane
    })


def b1_diameter(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """B1: linear regression + logistic regression on log(diameter) only.

    PL: B1: regresja liniowa + logistyczna wyłącznie na logarytmie średnicy.
    """
    return _fit_predict(train, val, ["log_diameter"], LinearRegression(), LogisticRegression(max_iter=1000))


def b2_linear(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """B2-lin: ridge + logistic regression on metadata and HU features (imputed, standardized).

    PL: B2-lin: regresja grzbietowa + logistyczna na cechach z metadanych i HU (uzupełnione braki, standaryzacja).
    """
    feats = METADATA_FEATURES + HU_FEATURES
    reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    return _fit_predict(train, val, feats, reg, clf)


def b2_boosting(train: pd.DataFrame, val: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """B2-gb: histogram gradient boosting (many small decision trees) on metadata and HU features.

    PL: B2-gb: gradient boosting (wiele małych drzew decyzyjnych) na cechach z metadanych i HU.
    """
    feats = METADATA_FEATURES + HU_FEATURES
    reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=seed)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    return _fit_predict(train, val, feats, reg, clf)


BASELINES: dict[str, Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]] = {
    "B0_trivial": b0_trivial,
    "B1_diameter": b1_diameter,
    "B2_linear": b2_linear,
    "B2_boosting": b2_boosting,
}


def run_cv(model_fn: Callable, data: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Cross-validate one baseline: train on K-1 folds, predict the held-out fold, repeat for every fold.

    Returns one prediction row per development lesion with its fold number.
    PL: Walidacja krzyżowa jednego baseline'u: uczymy na K-1 foldach, przewidujemy pozostały fold, dla każdego foldu.
    """
    data = data.merge(folds[["lesion_id", "fold"]], on="lesion_id", how="inner", validate="one_to_one")
    parts = []
    for k in sorted(data["fold"].unique()):
        train, val = data[data["fold"] != k], data[data["fold"] == k]
        pred = model_fn(train, val)
        pred["fold"] = k
        parts.append(pred)
    return pd.concat(parts, ignore_index=True)
