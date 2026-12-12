"""Experiment runner: trains one network per cross-validation fold and writes prediction CSVs.

For every outer fold k:
  1. training part = folds != k, split again by patient into inner-train (85 %) and inner-validation (15 %);
     the inner-validation set drives checkpoint selection and early stopping,
  2. the outer fold k is NEVER seen during training or model selection – it is only predicted at the end,
  3. predictions -> results/predictions/<experiment>_fold<k>.csv; all folds -> <experiment>_cv.csv.
Already finished folds are skipped, so after a Colab disconnect the same command simply continues.

PL: Uruchamianie eksperymentu: jedna sieć na każdy fold CV, zapis predykcji do CSV. Fold zewnętrzny k NIGDY nie jest
PL: używany do treningu ani wyboru modelu (do tego służy wewnętrzna walidacja 15% pacjentów z części treningowej).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import lightning as L
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint, OnExceptionCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.data import NoduleDataModule, load_metadata, load_planes_cache
from src.evaluate import merge_with_metadata, metrics_per_fold, summarize_folds
from src.lit_module import LitNodule
from src.losses import OUT_DIM
from src.models import build_model
from src.splits import make_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def output_root() -> Path:
    """Where checkpoints and results go: $DLF_OUTPUT_DIR on Colab (Google Drive), else the project folder.

    PL: Gdzie trafiają checkpointy i wyniki: $DLF_OUTPUT_DIR na Colabie (Dysk Google), w innym razie folder projektu.
    """
    return Path(os.environ.get("DLF_OUTPUT_DIR", PROJECT_ROOT))


def load_config(path: str | Path) -> dict:
    """Read a YAML experiment config.

    PL: Wczytuje konfigurację eksperymentu z pliku YAML.
    """
    with open(path) as f:
        return yaml.safe_load(f)


class LossHistory(Callback):
    """Collect epoch-level train/val loss and MAE and save the learning curves as PNG (independent of the logger).

    PL: Zbiera stratę i MAE po każdej epoce i zapisuje krzywe uczenia jako PNG (niezależnie od loggera).
    """

    def __init__(self, png_path: Path):
        self.png_path, self.val_rows, self.train_rows = png_path, {}, {}

    @staticmethod
    def _metrics(trainer: L.Trainer, prefix: str) -> dict[str, float]:
        return {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith(prefix)}

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # Validation metrics of the current epoch are final here.
        # PL: Metryki walidacyjne bieżącej epoki są tu już policzone.
        if not trainer.sanity_checking:
            self.val_rows[trainer.current_epoch] = self._metrics(trainer, "val/")

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # Epoch-level training metrics of the PREVIOUS epoch become available only now.
        # PL: Metryki treningowe POPRZEDNIEJ epoki są dostępne dopiero teraz.
        if trainer.current_epoch > 0:
            self.train_rows[trainer.current_epoch - 1] = self._metrics(trainer, "train/")

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        last_epoch = max(self.val_rows) if self.val_rows else trainer.current_epoch
        self.train_rows[last_epoch] = self._metrics(trainer, "train/")
        epochs = sorted(set(self.val_rows) | set(self.train_rows))
        if not epochs:
            return
        h = pd.DataFrame([{"epoch": e, **self.train_rows.get(e, {}), **self.val_rows.get(e, {})} for e in epochs])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for ax, metric in zip(axes, ["loss", "mae"]):
            for split in ["train", "val"]:
                col = f"{split}/{metric}"
                if col in h:
                    ax.plot(h["epoch"], h[col], marker="o", ms=3, label=split)
            ax.set(xlabel="epoch", title=metric)
            ax.grid(ls="--", alpha=0.5)
            ax.legend()
        self.png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(self.png_path, dpi=120)
        plt.close(fig)
        h.to_csv(self.png_path.with_suffix(".csv"), index=False)


def prepare_data(cfg: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Development lesions with folds and a row index into the planes cache.

    PL: Zmiany ze zbioru deweloperskiego z numerem foldu i indeksem wiersza w cache przekrojów.
    """
    meta = load_metadata(DATA_DIR)
    test_split = pd.read_csv(DATA_DIR / "splits" / "test_split.csv")
    folds = pd.read_csv(DATA_DIR / "splits" / "cv_folds.csv")
    planes, order = load_planes_cache(DATA_DIR / "cache" / cfg.get("cache_file", "planes_96.npy"))
    meta["cache_idx"] = meta["lesion_id"].map(pd.Series(np.arange(len(order)), index=order))
    assert meta["cache_idx"].notna().all(), "Planes cache does not match lesions.csv – rebuild it."
    dev = meta[meta["lesion_id"].isin(test_split.loc[test_split["split"] == "dev", "lesion_id"])]
    dev = dev.merge(folds[["lesion_id", "fold"]], on="lesion_id", validate="one_to_one")
    dev["cache_idx"] = dev["cache_idx"].astype(int)
    return dev.reset_index(drop=True), planes


def pick_precision(cfg: dict, override: str | None = None) -> str:
    """Numerical precision for training.

    GTX 16xx cards (e.g. the laptop's GTX 1650) are known to produce NaN with float16 mixed precision
    (they also have no tensor cores, so fp16 brings little speed-up) -> full float32 there.
    PL: Precyzja obliczeń. Karty GTX 16xx (np. GTX 1650 w laptopie) dają NaN przy mieszanej precyzji float16
    PL: (i nie mają rdzeni tensorowych, więc fp16 prawie nie przyspiesza) -> na nich pełne float32.
    """
    if not torch.cuda.is_available():
        return "32-true"
    if override:
        return override
    gpu = torch.cuda.get_device_name(0)
    if "GTX 16" in gpu:
        print(f"{gpu}: float16 is unreliable on GTX 16xx -> using 32-true precision.")
        return "32-true"
    return cfg.get("precision", "16-mixed")


def make_logger(cfg: dict, fold: int):
    """Comet logger if enabled and configured, otherwise a local CSV logger.

    PL: Logger Comet, jeśli włączony i skonfigurowany, w przeciwnym razie lokalny logger CSV.
    """
    name = f"{cfg['experiment']}_fold{fold}"
    if cfg.get("comet", False):
        try:
            from lightning.pytorch.loggers import CometLogger
            # auto_metric_logging=False: otherwise Comet also records the AMP-scaled loss (x65536), as in lab 5.
            # PL: auto_metric_logging=False: inaczej Comet zapisuje też stratę przeskalowaną przez AMP (x65536), jak w lab 5.
            return CometLogger(project=cfg.get("comet_project", "dlf-lung-nodules"), name=name,
                               auto_metric_logging=False, log_code=False, log_git_metadata=False)
        except Exception as e:   # no key / no internet -> do not lose the run / PL: brak klucza lub internetu
            print(f"Comet unavailable ({e}); using CSV logger.")
    return CSVLogger(save_dir=output_root() / "logs", name=cfg["experiment"], version=f"fold{fold}")


def run_fold(cfg: dict, fold: int, dev: pd.DataFrame, planes: np.ndarray, fast_dev_run: bool = False,
             overfit_batches: float = 0.0, precision: str | None = None) -> pd.DataFrame | None:
    """Train on folds != `fold` (with an inner validation split) and predict fold `fold`.

    PL: Trening na foldach != `fold` (z wewnętrzną walidacją) i predykcja foldu `fold`.
    """
    exp, out = cfg["experiment"], output_root()
    L.seed_everything(cfg.get("seed", 42), workers=True)

    # 1. Outer split: train part vs held-out fold; inner split of the train part BY PATIENT.
    # PL: 1. Podział zewnętrzny: część treningowa vs odłożony fold; wewnętrzny podział części treningowej PO PACJENCIE.
    train_all = dev[dev["fold"] != fold].reset_index(drop=True)
    outer = dev[dev["fold"] == fold].reset_index(drop=True)
    inner = make_test_split(train_all, test_frac=0.15, seed=cfg.get("seed", 42))
    is_inner_val = inner["split"].eq("test").to_numpy()
    train_t, val_t = train_all[~is_inner_val], train_all[is_inner_val]

    dm = NoduleDataModule(planes, train_t, val_t, outer, crop_size=cfg["crop_size"], input_size=cfg["input_size"],
                          batch_size=cfg["batch_size"], jitter=cfg.get("jitter", 2),
                          imagenet_norm=cfg.get("pretrained", True), representation=cfg["representation"])

    # 2. Model and training callbacks (checkpoint on inner-validation loss, early stopping, crash checkpoint).
    # PL: 2. Model i callbacki (checkpoint wg straty na wewnętrznej walidacji, early stopping, checkpoint przy awarii).
    out_dim = OUT_DIM[cfg["objective"]]
    lit = LitNodule(build_model(cfg, out_dim), cfg["objective"], lr=cfg["lr"],
                    weight_decay=cfg["weight_decay"], max_epochs=cfg["max_epochs"])
    debug = bool(fast_dev_run or overfit_batches)
    # Debug runs write to a separate folder so that a real run never resumes from them.
    # PL: Przebiegi testowe zapisują do osobnego folderu, żeby prawdziwy trening nigdy z nich nie wznawiał.
    ckpt_dir = out / "models" / ("_debug" if debug else exp) / f"fold{fold}"
    if debug:
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    checkpoint = ModelCheckpoint(dirpath=ckpt_dir, monitor="val/loss", mode="min", save_top_k=1, save_last=True,
                                 filename="best-{epoch:02d}", auto_insert_metric_name=False)
    callbacks = [checkpoint,
                 EarlyStopping(monitor="val/loss", mode="min", patience=cfg.get("patience", 7), check_finite=True),
                 OnExceptionCheckpoint(dirpath=ckpt_dir),
                 LossHistory(out / "results" / "curves" / f"{'_debug' if debug else exp}_fold{fold}.png")]
    logger = make_logger(cfg, fold) if not fast_dev_run else False
    precision = pick_precision(cfg, precision)
    trainer = L.Trainer(max_epochs=cfg["max_epochs"], accelerator="auto", devices=1, precision=precision,
                        callbacks=callbacks, logger=logger, log_every_n_steps=10, fast_dev_run=fast_dev_run,
                        overfit_batches=overfit_batches, max_time=cfg.get("max_time"), enable_model_summary=False)
    if logger and hasattr(logger, "log_hyperparams"):
        logger.log_hyperparams({**cfg, "fold": fold, "n_train": len(train_t), "n_inner_val": len(val_t),
                                "precision_used": precision})

    # 3. Train; resume from last.ckpt if a previous run of this fold was interrupted.
    # PL: 3. Trening; wznowienie z last.ckpt, jeśli poprzedni przebieg tego foldu został przerwany.
    last = ckpt_dir / "last.ckpt"
    t0 = time.perf_counter()
    trainer.fit(lit, datamodule=dm, ckpt_path=str(last) if last.exists() and not debug else None)
    if debug:
        return None

    # Record training cost (wall time, epochs, parameters) for the cost comparison in the report.
    # PL: Zapisujemy koszt treningu (czas, epoki, parametry) do porównania kosztów w raporcie.
    timing_path = out / "results" / "timing.csv"
    timing = pd.DataFrame([{"experiment": exp, "fold": fold, "seconds": time.perf_counter() - t0,
                            "epochs": trainer.current_epoch, "precision": precision,
                            "parameters": sum(p.numel() for p in lit.net.parameters()),
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}])
    timing.to_csv(timing_path, mode="a", header=not timing_path.exists(), index=False)

    # 4. Reload the best checkpoint and predict the outer fold.
    # PL: 4. Wczytujemy najlepszy checkpoint i przewidujemy fold zewnętrzny.
    best = LitNodule.load_from_checkpoint(checkpoint.best_model_path, net=build_model(cfg, out_dim, pretrained=False))
    batches = trainer.predict(best, datamodule=dm)
    pred = {k: torch.cat([b[k] for b in batches]).numpy() for k in batches[0]}
    rows = pred.pop("row")
    table = pd.DataFrame({"lesion_id": outer["lesion_id"].to_numpy()[rows], "fold": fold, **pred})
    if logger and hasattr(logger, "experiment") and hasattr(logger.experiment, "end"):
        logger.experiment.end()
    return table


def run_experiment(cfg: dict, folds: list[int] | None = None, fast_dev_run: bool = False,
                   overfit_batches: float = 0.0, precision: str | None = None) -> None:
    """Run all requested folds of one experiment, skipping folds whose predictions already exist.

    PL: Uruchamia wszystkie wskazane foldy eksperymentu, pomijając foldy z gotowymi predykcjami.
    """
    torch.set_float32_matmul_precision("high")
    exp = cfg["experiment"]
    pred_dir = output_root() / "results" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    dev, planes = prepare_data(cfg)
    folds = folds if folds is not None else cfg.get("folds", sorted(dev["fold"].unique()))

    for k in folds:
        path = pred_dir / f"{exp}_fold{k}.csv"
        if path.exists() and not (fast_dev_run or overfit_batches):
            print(f"[{exp}] fold {k}: predictions exist, skipping.")
            continue
        print(f"[{exp}] fold {k}: training ...")
        table = run_fold(cfg, k, dev, planes, fast_dev_run=fast_dev_run, overfit_batches=overfit_batches,
                         precision=precision)
        if table is not None:
            table.to_csv(path, index=False)
            print(f"[{exp}] fold {k}: saved {path}")

    # Combine folds and print a short summary when every fold is done.
    # PL: Łączymy foldy i wypisujemy krótkie podsumowanie, gdy wszystkie są gotowe.
    all_folds = sorted(dev["fold"].unique())
    parts = [pred_dir / f"{exp}_fold{k}.csv" for k in all_folds]
    if all(p.exists() for p in parts):
        cv = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        cv.to_csv(pred_dir / f"{exp}_cv.csv", index=False)
        summary = summarize_folds(metrics_per_fold(merge_with_metadata(cv, load_metadata(DATA_DIR))))
        print(f"\n[{exp}] cross-validation summary:")
        print(summary.round(4).to_string())


def benchmark(cfg: dict, n_epochs: int = 2, precision: str | None = None) -> dict:
    """Measure training cost of one config under identical conditions: seconds per epoch and peak GPU memory.

    Trains fold 0 for `n_epochs` without logging or checkpoints and times the LAST epoch (the first one includes
    warm-up such as cuDNN autotuning and downloading weights).
    PL: Mierzy koszt treningu jednej konfiguracji w identycznych warunkach: sekundy na epokę i szczytowe zużycie
    PL: pamięci GPU. Trenuje fold 0 przez `n_epochs` bez logów i checkpointów; mierzy OSTATNIĄ epokę.
    """
    L.seed_everything(cfg.get("seed", 42), workers=True)
    dev, planes = prepare_data(cfg)
    train_t = dev[dev["fold"] != 0]
    dm = NoduleDataModule(planes, train_t, train_t.iloc[:64], train_t.iloc[:64], crop_size=cfg["crop_size"],
                          input_size=cfg["input_size"], batch_size=cfg["batch_size"], jitter=cfg.get("jitter", 2),
                          imagenet_norm=cfg.get("pretrained", True), representation=cfg["representation"])
    lit = LitNodule(build_model(cfg, OUT_DIM[cfg["objective"]]), cfg["objective"], lr=cfg["lr"],
                    weight_decay=cfg["weight_decay"], max_epochs=n_epochs)

    class EpochTimer(Callback):
        # Wall time of every training epoch.
        # PL: Czas każdej epoki treningu.
        def __init__(self):
            self.times = []

        def on_train_epoch_start(self, trainer, pl_module):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def on_train_epoch_end(self, trainer, pl_module):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.t0)

    timer = EpochTimer()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer = L.Trainer(max_epochs=n_epochs, accelerator="auto", devices=1, precision=pick_precision(cfg, precision),
                        callbacks=[timer], logger=False, enable_checkpointing=False, enable_model_summary=False,
                        num_sanity_val_steps=0, limit_val_batches=0)
    trainer.fit(lit, datamodule=dm)
    return {"experiment": cfg["experiment"], "sec_per_epoch": timer.times[-1],
            "train_lesions": len(train_t), "parameters": sum(p.numel() for p in lit.net.parameters()),
            "peak_vram_MB": torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else float("nan"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
