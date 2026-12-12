"""LightningModule: wraps a plain network and defines training, validation and prediction.

What Lightning does for us in every training step (what we would write by hand in lab 3):
model.train() -> forward -> loss -> optimizer.zero_grad() -> loss.backward() -> optimizer.step(),
and in validation/prediction: model.eval() + torch.inference_mode(). It also moves batches to the GPU,
handles mixed precision and calls the learning-rate scheduler.

PL: LightningModule: opakowuje zwykłą sieć i definiuje trening, walidację i predykcję. W każdym kroku treningu
PL: Lightning robi za nas: model.train() -> forward -> strata -> zero_grad() -> backward() -> step(),
PL: a w walidacji/predykcji: model.eval() + torch.inference_mode(). Przenosi też batch na GPU,
PL: obsługuje mieszaną precyzję i wywołuje harmonogram learning rate.
"""

from __future__ import annotations

import lightning as L
import torch
import torch.nn as nn
from torchmetrics import MeanAbsoluteError

from src.losses import compute_loss, to_predictions


class LitNodule(L.LightningModule):
    """Training logic shared by all objectives and networks.

    PL: Logika treningu wspólna dla wszystkich funkcji celu i sieci.
    """

    def __init__(self, net: nn.Module, objective: str, lr: float = 1e-4, weight_decay: float = 1e-2,
                 max_epochs: int = 30):
        super().__init__()
        # Store hyperparameters in the checkpoint (the network itself is passed again when loading).
        # PL: Zapisujemy hiperparametry w checkpoincie (samą sieć podajemy ponownie przy wczytywaniu).
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        # TorchMetrics only for monitoring; final evaluation is done from saved predictions (src/evaluate.py).
        # PL: TorchMetrics tylko do podglądu; ostateczna ocena z zapisanych predykcji (src/evaluate.py).
        self.train_mae = MeanAbsoluteError()
        self.val_mae = MeanAbsoluteError()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _shared_step(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        # Forward pass, loss and predicted mean rating for one batch.
        # PL: Przejście w przód, strata i przewidywana średnia ocena dla jednego batcha.
        out = self(batch["x"])
        loss = compute_loss(self.hparams.objective, out, batch)
        pred_mean = to_predictions(self.hparams.objective, out)["pred_mean"]
        return loss, pred_mean

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, pred = self._shared_step(batch)
        self.train_mae.update(pred, batch["mal_mean"])
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/mae", self.train_mae, on_step=False, on_epoch=True)
        return loss   # Lightning calls backward() and optimizer.step() on this / PL: na tym Lightning robi backward() i step()

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        loss, pred = self._shared_step(batch)
        self.val_mae.update(pred, batch["mal_mean"])
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/mae", self.val_mae, on_step=False, on_epoch=True, prog_bar=True)

    def predict_step(self, batch: dict, batch_idx: int) -> dict[str, torch.Tensor]:
        # Predictions in the shared format + row index (to match lesion ids afterwards).
        # PL: Predykcje we wspólnym formacie + indeks wiersza (żeby potem dopasować id zmian).
        preds = to_predictions(self.hparams.objective, self(batch["x"]))
        preds["row"] = batch["row"]
        return {k: v.detach().cpu() for k, v in preds.items()}

    def configure_optimizers(self):
        # AdamW + cosine decay of the learning rate over all epochs (as in lab 5).
        # PL: AdamW + kosinusowe zmniejszanie learning rate przez wszystkie epoki (jak w lab 5).
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams.max_epochs)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}
