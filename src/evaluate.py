"""Shared evaluation code: the SAME functions score every model (sklearn baselines and neural networks).

Prediction table format (one row per lesion, one CSV per experiment):
    lesion_id       – lesion identifier
    fold            – CV fold in which the lesion was a validation case (or -1 for the test set)
    pred_mean       – predicted mean malignancy rating on the 1–5 scale            (required)
    prob_malignant  – predicted probability of "malignant" (mean rating > 3)      (optional)
    pred_p1..pred_p5 – predicted distribution of reader votes over levels 1..5    (optional)

PL: Wspólny kod ewaluacji: te same funkcje oceniają każdy model (baseline'y sklearn i sieci).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

# Diameter bins used for the size-matched analysis (shortcut check).
# PL: Przedziały średnicy do analizy "dopasowanej rozmiarem" (sprawdzenie skrótu średnicy).
DIAMETER_BINS: list[float] = [0, 6, 10, 20, 60]


# ---------------------------------------------------------------------------
# Single metrics
# PL: Pojedyncze metryki
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    """ECE: average gap between predicted probability and observed frequency, over equal-width bins.

    PL: ECE: średnia (ważona liczbą przykładów) różnica między przewidywanym prawdopodobieństwem
    PL: a faktyczną częstością, liczona w 10 równych przedziałach prawdopodobieństwa.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    bin_id = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_id == b
        if mask.any():
            ece += mask.mean() * abs(prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def vote_nll(pred_dist: np.ndarray, target_dist: np.ndarray, eps: float = 1e-7) -> float:
    """Cross-entropy between the reader vote distribution and the predicted distribution (lower = better).

    PL: Entropia krzyżowa między rozkładem głosów lekarzy a przewidzianym rozkładem (mniej = lepiej).
    """
    p = np.clip(pred_dist, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-(target_dist * np.log(p)).sum(axis=1).mean())


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """All candidate metrics for one table of predictions merged with metadata.

    `df` needs: pred_mean, mal_mean, naive_label, mal_n, mal_p1..mal_p5 and optionally
    prob_malignant, pred_p1..pred_p5.
    PL: Wszystkie metryki-kandydatki dla jednej tabeli predykcji połączonej z metadanymi.
    """
    out: dict[str, float] = {"n": len(df)}

    # 1. Full-cohort regression metrics against the mean reader rating.
    # PL: 1. Metryki regresyjne na całej kohorcie względem średniej oceny lekarzy.
    err = df["pred_mean"] - df["mal_mean"]
    out["mae"] = float(err.abs().mean())
    out["rmse"] = float(np.sqrt((err**2).mean()))
    # Spearman is undefined for a constant prediction (e.g. the trivial baseline) -> NaN.
    # PL: Spearman nie jest określony dla stałej predykcji (np. baseline trywialny) -> NaN.
    constant = df["pred_mean"].nunique() < 2
    out["spearman"] = np.nan if (constant or len(df) < 3) else float(spearmanr(df["pred_mean"], df["mal_mean"]).statistic)

    # 2. Binary-subset metrics (naive label: mean < 3 vs > 3), comparable with the literature.
    # PL: 2. Metryki na podzbiorze binarnym (średnia < 3 vs > 3), porównywalne z literaturą.
    b = df.dropna(subset=["naive_label"])
    y = b["naive_label"].to_numpy().astype(int)
    score = b["prob_malignant"].to_numpy() if "prob_malignant" in b else b["pred_mean"].to_numpy()
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, score))
        threshold = 0.5 if "prob_malignant" in b else 3.0
        out["balanced_acc"] = float(balanced_accuracy_score(y, (score > threshold).astype(int)))
    else:
        out["auc"] = out["balanced_acc"] = np.nan
    if "prob_malignant" in b and len(b):
        prob = b["prob_malignant"].to_numpy()
        out["brier"] = float(brier_score_loss(y, prob))
        out["ece"] = expected_calibration_error(y, prob)

    # 3. Vote-distribution metric on lesions with >= 2 readers (only models that output a distribution).
    # PL: 3. Metryka rozkładu głosów na zmianach z >= 2 lekarzami (tylko modele zwracające rozkład).
    pred_cols = [f"pred_p{k}" for k in range(1, 6)]
    if all(c in df for c in pred_cols):
        m = df[df["mal_n"] >= 2]
        if len(m):
            target = m[[f"mal_p{k}" for k in range(1, 6)]].to_numpy()
            out["vote_nll"] = vote_nll(m[pred_cols].to_numpy(), target)
    return out


# ---------------------------------------------------------------------------
# Folds and subgroups
# PL: Foldy i podgrupy
# ---------------------------------------------------------------------------

def merge_with_metadata(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Attach labels and subgroup columns from load_metadata() to a prediction table.

    PL: Dołącza etykiety i kolumny podgrup z load_metadata() do tabeli predykcji.
    """
    keep = ["lesion_id", "patient", "mal_mean", "mal_n", "naive_label", "is_ambiguous", "crosses_boundary",
            "is_padded", "slice_group", "diameter_mm", "n_readers", "mal_range"] + [f"mal_p{k}" for k in range(1, 6)]
    return preds.merge(meta[keep], on="lesion_id", how="left", validate="many_to_one")


def metrics_per_fold(df: pd.DataFrame) -> pd.DataFrame:
    """Metrics computed separately inside every fold (one row per fold).

    PL: Metryki liczone osobno w każdym foldzie (jeden wiersz na fold).
    """
    rows = [{"fold": k, **compute_metrics(g)} for k, g in df.groupby("fold")]
    return pd.DataFrame(rows)


def summarize_folds(per_fold: pd.DataFrame) -> pd.Series:
    """Mean and standard deviation over folds, formatted as two entries per metric (<m>_mean, <m>_std).

    PL: Średnia i odchylenie standardowe po foldach (dla każdej metryki: <m>_mean, <m>_std).
    """
    cols = [c for c in per_fold.columns if c not in ("fold", "n")]
    out = {}
    for c in cols:
        out[f"{c}_mean"] = per_fold[c].mean()
        out[f"{c}_std"] = per_fold[c].std(ddof=1)
    return pd.Series(out)


def subgroup_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks of all subgroups reported in the project.

    PL: Maski logiczne wszystkich podgrup raportowanych w projekcie.
    """
    masks = {
        "all": pd.Series(True, index=df.index),
        "ambiguous [2.5,3.5]": df["is_ambiguous"],
        "non-ambiguous": ~df["is_ambiguous"],
        "thin slices": df["slice_group"] == "thin",
        "thick slices": df["slice_group"] == "thick",
        "padded cube": df["is_padded"],
        "no padding": ~df["is_padded"],
        "1 reader": df["n_readers"] == 1,
        ">=2 readers": df["n_readers"] >= 2,
        "readers disagree (cross 3)": df["crosses_boundary"],
    }
    # Size-matched groups: lesions of similar diameter.
    # PL: Grupy dopasowane rozmiarem: zmiany o podobnej średnicy.
    bins = pd.cut(df["diameter_mm"], DIAMETER_BINS)
    for interval in bins.cat.categories:
        masks[f"diameter {interval.left:g}-{interval.right:g} mm"] = bins == interval
    return masks


def metrics_by_subgroup(df: pd.DataFrame, metrics: tuple[str, ...] = ("mae", "spearman", "auc")) -> pd.DataFrame:
    """Selected metrics in every subgroup (pooled over folds), with the subgroup size.

    PL: Wybrane metryki w każdej podgrupie (wszystkie foldy razem) z liczbą zmian w podgrupie.
    """
    rows = []
    for name, mask in subgroup_masks(df).items():
        sub = df[mask.fillna(False).astype(bool)]
        res = compute_metrics(sub) if len(sub) > 2 else {}
        rows.append({"subgroup": name, "n": len(sub), **{m: res.get(m, np.nan) for m in metrics}})
    return pd.DataFrame(rows)


def reliability_curve(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Points of a reliability diagram: mean predicted probability vs observed frequency per bin.

    PL: Punkty wykresu kalibracji: średnie przewidziane prawdopodobieństwo vs faktyczna częstość w przedziale.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    bin_id = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_id == b
        if mask.any():
            rows.append({"bin": b, "mean_prob": prob[mask].mean(), "observed": y_true[mask].mean(), "n": int(mask.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Uncertainty of test-set results
# PL: Niepewność wyników na zbiorze testowym
# ---------------------------------------------------------------------------

def patient_bootstrap(tables: dict[str, pd.DataFrame], n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Paired patient-level bootstrap of MAE and AUC for several models scored on the same lesions.

    In every resample, patients (not lesions) are drawn with replacement, because lesions of one patient are not
    independent; the SAME patients are used for every model, so differences between models are paired.
    Returns one row per resample and model.
    PL: Sparowany bootstrap po pacjentach dla MAE i AUC kilku modeli ocenianych na tych samych zmianach.
    PL: Losujemy ze zwracaniem pacjentów (nie zmiany), bo zmiany jednego pacjenta nie są niezależne; te same
    PL: losowania dla każdego modelu, więc różnice między modelami są sparowane.
    """
    rng = np.random.default_rng(seed)
    first = next(iter(tables.values()))
    patients = first["patient"].unique()
    # Row indices of every patient, identical lesion order in all tables.
    # PL: Indeksy wierszy każdego pacjenta, ta sama kolejność zmian we wszystkich tabelach.
    tables = {n: t.set_index("lesion_id").loc[first["lesion_id"]].reset_index() for n, t in tables.items()}
    rows_of = first.groupby("patient").indices
    rows = []
    for b in range(n_boot):
        idx = np.concatenate([rows_of[p] for p in rng.choice(patients, size=len(patients), replace=True)])
        for name, t in tables.items():
            s = t.iloc[idx]
            row = {"boot": b, "model": name, "mae": float((s["pred_mean"] - s["mal_mean"]).abs().mean())}
            bin_ = s.dropna(subset=["naive_label"])
            score = bin_["prob_malignant"] if "prob_malignant" in bin_ else bin_["pred_mean"]
            y = bin_["naive_label"].astype(int)
            row["auc"] = float(roc_auc_score(y, score)) if y.nunique() == 2 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_summary(boot: pd.DataFrame, reference: str) -> pd.DataFrame:
    """95 % percentile intervals of MAE / AUC per model and of the paired difference to `reference`.

    diff = model - reference (MAE: negative = model better; AUC: positive = model better).
    PL: 95-procentowe przedziały percentylowe MAE / AUC dla modeli i sparowanej różnicy względem `reference`.
    """
    wide = {m: boot.pivot(index="boot", columns="model", values=m) for m in ("mae", "auc")}
    rows = []
    for model in wide["mae"].columns:
        row = {"model": model}
        for m, w in wide.items():
            row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(w[model], [2.5, 97.5])
            if model != reference:
                d = w[model] - w[reference]
                row[f"{m}_diff_lo"], row[f"{m}_diff_hi"] = np.nanpercentile(d, [2.5, 97.5])
                row[f"{m}_p_better"] = float(np.nanmean(d < 0) if m == "mae" else np.nanmean(d > 0))
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")
