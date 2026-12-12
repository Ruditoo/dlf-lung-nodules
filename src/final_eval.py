"""Final, single use of the held-out test set (Stage 5).

Pre-registered before any test prediction was made (decision of 12.12.2026):
  * PRIMARY result  = ensemble of the five cross-validation models of the final configuration (their predictions
    are averaged). No new training is needed and every member was selected on its own inner validation set.
  * SECONDARY rows  = (a) the five fold models scored one by one (mean ± SD shows model-to-model variability),
                      (b) one model retrained on the whole development set for a fixed number of epochs
                          (median best epoch of the five CV runs, because no validation data is left for early stopping),
                      (c) baselines B0–B2 refitted on the whole development set, and the soft-label / B3 ensembles.
Nothing computed on the test set is used to choose or tune anything.

PL: Jednorazowe użycie zbioru testowego. Wynik główny = ensemble (średnia predykcji) 5 modeli z walidacji
PL: krzyżowej. Wiersze dodatkowe: pojedyncze modele z CV, model douczony na całym zbiorze deweloperskim
PL: (stała liczba epok = mediana najlepszych epok z CV), baseline'y B0–B2 i ensemble soft / B3.
PL: Nic policzonego na teście nie służy do wyboru ani strojenia.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from src.baselines import BASELINES, add_metadata_features, load_or_compute_hu_features
from src.data import NoduleDataModule, NoduleDataset2p5D, NoduleDataset3D, find_cubes_dir, load_metadata, load_planes_cache
from src.lit_module import LitNodule
from src.losses import OUT_DIM, to_predictions
from src.models import build_model
from src.train import DATA_DIR, LossHistory, make_logger, output_root, pick_precision

PRED_COLS = [f"pred_p{k}" for k in range(1, 6)]


# ---------------------------------------------------------------------------
# Data
# PL: Dane
# ---------------------------------------------------------------------------

def prepare_dev_test(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Development lesions (with CV fold), test lesions and the input cache of the config.

    PL: Zmiany deweloperskie (z numerem foldu), zmiany testowe i cache wejść dla danej konfiguracji.
    """
    meta = load_metadata(DATA_DIR)
    split = pd.read_csv(DATA_DIR / "splits" / "test_split.csv")
    folds = pd.read_csv(DATA_DIR / "splits" / "cv_folds.csv")
    arrays, order = load_planes_cache(DATA_DIR / "cache" / cfg.get("cache_file", "planes_96.npy"))
    meta["cache_idx"] = meta["lesion_id"].map(pd.Series(np.arange(len(order)), index=order))
    assert meta["cache_idx"].notna().all(), "Input cache does not match lesions.csv – rebuild it."
    meta["cache_idx"] = meta["cache_idx"].astype(int)
    is_test = meta["lesion_id"].isin(split.loc[split["split"] == "test", "lesion_id"])
    dev = meta[~is_test].merge(folds[["lesion_id", "fold"]], on="lesion_id", validate="one_to_one")
    test = meta[is_test].copy()
    test["fold"] = -1
    # Safety check: no patient may appear in both sets.
    # PL: Kontrola: żaden pacjent nie może być w obu zbiorach.
    assert not set(dev["patient"]) & set(test["patient"]), "Patient overlap between development and test set!"
    return dev.reset_index(drop=True), test.reset_index(drop=True), arrays


def make_dataset(cfg: dict, arrays: np.ndarray, table: pd.DataFrame, train: bool = False):
    """Dataset of the representation used by the config (no augmentation unless train=True).

    PL: Zbiór danych dla reprezentacji z konfiguracji (bez augmentacji, chyba że train=True).
    """
    cls = NoduleDataset3D if cfg["representation"] == "3d" else NoduleDataset2p5D
    return cls(arrays, table, crop_size=cfg["crop_size"], input_size=cfg["input_size"], train=train,
               jitter=cfg.get("jitter", 2), imagenet_norm=cfg.get("pretrained", True))


# ---------------------------------------------------------------------------
# Checkpoints and prediction
# PL: Checkpointy i predykcja
# ---------------------------------------------------------------------------

def best_checkpoint(ckpt_dir: Path) -> Path:
    """Path of the best checkpoint of one CV run (the one selected on the inner validation set).

    The path stored by ModelCheckpoint inside last.ckpt is preferred; otherwise the single best-*.ckpt file.
    PL: Ścieżka najlepszego checkpointu jednego przebiegu CV (wybranego na wewnętrznej walidacji).
    PL: Najpierw ścieżka zapisana przez ModelCheckpoint w last.ckpt, w przeciwnym razie jedyny plik best-*.ckpt.
    """
    last = ckpt_dir / "last.ckpt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False).get("callbacks", {})
        for key, value in state.items():
            if key.startswith("ModelCheckpoint") and value.get("best_model_path"):
                # Use only the file name: the run may have been made on another machine (e.g. Colab).
                # PL: Bierzemy tylko nazwę pliku: trening mógł odbyć się na innej maszynie (np. Colab).
                candidate = ckpt_dir / Path(value["best_model_path"]).name
                if candidate.exists():
                    return candidate
    found = sorted(ckpt_dir.glob("best-*.ckpt"))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected exactly one best-*.ckpt in {ckpt_dir}, found {len(found)}.")
    return found[0]


def best_epoch(ckpt_path: Path) -> int:
    """Epoch index (0-based) encoded in a checkpoint name such as best-17.ckpt.

    PL: Numer epoki (od 0) zapisany w nazwie checkpointu, np. best-17.ckpt.
    """
    return int(re.search(r"best-(\d+)", ckpt_path.name).group(1))


def load_model(cfg: dict, ckpt_path: Path) -> LitNodule:
    """Load a trained LitNodule in evaluation mode.

    PL: Wczytuje wytrenowany LitNodule w trybie ewaluacji.
    """
    net = build_model(cfg, OUT_DIM[cfg["objective"]], pretrained=False)
    lit = LitNodule.load_from_checkpoint(ckpt_path, net=net, map_location="cpu")
    return lit.eval()


@torch.inference_mode()
def predict(lit: LitNodule, cfg: dict, arrays: np.ndarray, table: pd.DataFrame, batch_size: int = 128) -> pd.DataFrame:
    """Predictions of one model for every row of `table`, in the shared prediction-table format.

    PL: Predykcje jednego modelu dla każdego wiersza `table`, we wspólnym formacie tabeli predykcji.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lit = lit.to(device)
    loader = DataLoader(make_dataset(cfg, arrays, table), batch_size=batch_size, shuffle=False, num_workers=0)
    parts = []
    for batch in loader:
        out = to_predictions(cfg["objective"], lit(batch["x"].to(device)))
        parts.append({k: v.cpu().numpy() for k, v in out.items()})
    pred = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return pd.DataFrame({"lesion_id": table["lesion_id"].to_numpy(), "fold": table["fold"].to_numpy(), **pred})


def ensemble(tables: list[pd.DataFrame], objective: str) -> pd.DataFrame:
    """Average the predictions of several models of the same objective.

    regression: mean of predicted ratings; soft: mean of the predicted vote distributions (expected rating and
    p4 + p5 recomputed from the averaged distribution); hard: mean of probabilities.
    PL: Uśrednia predykcje kilku modeli tej samej funkcji celu. regression: średnia ocen; soft: średnia rozkładów
    PL: (ocena oczekiwana i p4 + p5 liczone ponownie z uśrednionego rozkładu); hard: średnia prawdopodobieństw.
    """
    ids = tables[0]["lesion_id"].to_numpy()
    assert all((t["lesion_id"].to_numpy() == ids).all() for t in tables), "Tables are not aligned."
    out = pd.DataFrame({"lesion_id": ids, "fold": -1})
    if objective == "regression":
        out["pred_mean"] = np.mean([t["pred_mean"] for t in tables], axis=0)
    elif objective == "soft":
        p = np.mean([t[PRED_COLS].to_numpy() for t in tables], axis=0)
        out[PRED_COLS] = p
        out["pred_mean"] = p @ np.arange(1, 6)
        out["prob_malignant"] = p[:, 3] + p[:, 4]
    elif objective == "hard":
        out["prob_malignant"] = np.mean([t["prob_malignant"] for t in tables], axis=0)
        out["pred_mean"] = 1 + 4 * out["prob_malignant"]
    else:
        raise ValueError(objective)
    return out


def test_with_cv_models(cfg: dict) -> pd.DataFrame:
    """Predict the test set with each of the five CV models and save the per-model tables and their ensemble.

    Writes results/predictions/<exp>_test_models.csv (column `fold` = which CV model) and <exp>_test_ensemble.csv.
    PL: Przewiduje zbiór testowy każdym z 5 modeli z CV i zapisuje tabele pojedynczych modeli oraz ensemble.
    """
    exp, out = cfg["experiment"], output_root()
    dev, test, arrays = prepare_dev_test(cfg)
    tables = []
    for k in sorted(dev["fold"].unique()):
        ckpt = best_checkpoint(out / "models" / exp / f"fold{k}")
        t = predict(load_model(cfg, ckpt), cfg, arrays, test)
        t["fold"] = k          # here: index of the CV model, not a data fold / PL: tu: numer modelu z CV
        tables.append(t)
        print(f"[{exp}] test predicted with fold-{k} model ({ckpt.name})")
    pred_dir = out / "results" / "predictions"
    pd.concat(tables, ignore_index=True).to_csv(pred_dir / f"{exp}_test_models.csv", index=False)
    ens = ensemble(tables, cfg["objective"])
    ens.to_csv(pred_dir / f"{exp}_test_ensemble.csv", index=False)
    return ens


# ---------------------------------------------------------------------------
# Retraining on the whole development set
# PL: Ponowny trening na całym zbiorze deweloperskim
# ---------------------------------------------------------------------------

def full_dev_epochs(cfg: dict) -> tuple[int, list[int]]:
    """Fixed epoch budget for retraining = median number of epochs to the best inner-validation checkpoint.

    PL: Stała liczba epok do ponownego treningu = mediana liczby epok do najlepszego checkpointu w CV.
    """
    exp, out = cfg["experiment"], output_root()
    epochs = [best_epoch(best_checkpoint(out / "models" / exp / f"fold{k}")) + 1 for k in range(5)]
    return int(np.median(epochs)), epochs


def train_full_dev(cfg: dict, precision: str | None = None) -> pd.DataFrame:
    """Train one model on ALL development lesions for a fixed number of epochs, then predict the test set.

    There is no validation set (every development lesion is used for training), so there is no early stopping and
    the cosine schedule runs over exactly the chosen number of epochs. The final weights are used.
    PL: Trenuje jeden model na WSZYSTKICH zmianach deweloperskich przez stałą liczbę epok, potem przewiduje test.
    PL: Nie ma zbioru walidacyjnego, więc nie ma early stoppingu; używamy wag z ostatniej epoki.
    """
    exp, out = cfg["experiment"], output_root()
    n_epochs, per_fold = full_dev_epochs(cfg)
    print(f"[{exp}] best epochs in CV: {per_fold} -> retraining for {n_epochs} epochs on all development lesions")
    L.seed_everything(cfg.get("seed", 42), workers=True)
    dev, test, arrays = prepare_dev_test(cfg)

    # The validation loader is required by the DataModule but switched off (limit_val_batches=0).
    # PL: DataModule wymaga loadera walidacyjnego, ale jest on wyłączony (limit_val_batches=0).
    dm = NoduleDataModule(arrays, dev, dev.iloc[:0], test, crop_size=cfg["crop_size"], input_size=cfg["input_size"],
                          batch_size=cfg["batch_size"], jitter=cfg.get("jitter", 2),
                          imagenet_norm=cfg.get("pretrained", True), representation=cfg["representation"])
    lit = LitNodule(build_model(cfg, OUT_DIM[cfg["objective"]]), cfg["objective"], lr=cfg["lr"],
                    weight_decay=cfg["weight_decay"], max_epochs=n_epochs)
    ckpt_dir = out / "models" / f"{exp}_full"
    checkpoint = ModelCheckpoint(dirpath=ckpt_dir, save_last=True, save_top_k=0)
    precision = pick_precision(cfg, precision)
    trainer = L.Trainer(max_epochs=n_epochs, accelerator="auto", devices=1, precision=precision,
                        callbacks=[checkpoint, LossHistory(out / "results" / "curves" / f"{exp}_full.png")],
                        logger=make_logger(cfg, "full"), limit_val_batches=0, num_sanity_val_steps=0,
                        log_every_n_steps=10, enable_model_summary=False)
    last = ckpt_dir / "last.ckpt"
    t0 = time.perf_counter()
    trainer.fit(lit, datamodule=dm, ckpt_path=str(last) if last.exists() else None)
    print(f"[{exp}] full-development training took {(time.perf_counter() - t0) / 60:.1f} min")
    if trainer.logger is not None and hasattr(trainer.logger, "experiment") and hasattr(trainer.logger.experiment, "end"):
        trainer.logger.experiment.end()

    table = predict(lit.eval(), cfg, arrays, test)
    table.to_csv(out / "results" / "predictions" / f"{exp}_test_full.csv", index=False)
    pd.DataFrame([{"experiment": exp, "epochs": n_epochs, "cv_best_epochs": str(per_fold)}]).to_csv(
        out / "results" / f"{exp}_full_epochs.csv", index=False)
    return table


# ---------------------------------------------------------------------------
# Baselines on the test set
# PL: Baseline'y na zbiorze testowym
# ---------------------------------------------------------------------------

def test_baselines(names: tuple[str, ...] = ("B0_trivial", "B1_diameter", "B2_boosting")) -> None:
    """Refit the baselines on the whole development set and predict the test set (<name>_test.csv).

    PL: Ponownie uczy baseline'y na całym zbiorze deweloperskim i przewiduje zbiór testowy (<name>_test.csv).
    """
    df = add_metadata_features(load_metadata(DATA_DIR))
    hu = load_or_compute_hu_features(df, find_cubes_dir(DATA_DIR), DATA_DIR / "cache" / "hu_features.csv")
    df = df.merge(hu, on="lesion_id", how="left", validate="one_to_one")
    split = pd.read_csv(DATA_DIR / "splits" / "test_split.csv")
    is_test = df["lesion_id"].isin(split.loc[split["split"] == "test", "lesion_id"])
    pred_dir = output_root() / "results" / "predictions"
    for name in names:
        pred = BASELINES[name](df[~is_test], df[is_test])
        pred["fold"] = -1
        pred.to_csv(pred_dir / f"{name}_test.csv", index=False)
        print(f"{name}: test predictions saved")
