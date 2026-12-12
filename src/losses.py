"""Training objectives and how each one turns network outputs into predictions.

regression : 1 output, squashed to the 1-5 scale, MSE against the mean reader rating (all lesions).
soft       : 5 outputs (softmax over ratings 1-5), cross-entropy against the reader vote distribution (soft label).
hard       : 1 output (logit), binary cross-entropy against the naive label; lesions with mean = 3 are masked
             out, i.e. the literature practice (baseline B3).

PL: Funkcje celu i sposób, w jaki każda z nich zamienia wyjście sieci na predykcje.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

OUT_DIM: dict[str, int] = {"regression": 1, "soft": 5, "hard": 1}
LEVELS = torch.arange(1, 6, dtype=torch.float32)   # rating levels 1..5 / PL: poziomy ocen 1..5


def compute_loss(objective: str, out: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Loss of one batch for the chosen objective.

    PL: Strata jednego batcha dla wybranej funkcji celu.
    """
    out = out.float()   # loss in full precision even under mixed precision / PL: strata w pełnej precyzji także przy AMP
    if objective == "regression":
        pred = 1 + 4 * torch.sigmoid(out[:, 0])          # always inside [1, 5] / PL: zawsze w przedziale [1, 5]
        return F.mse_loss(pred, batch["mal_mean"])
    if objective == "soft":
        # Soft cross-entropy: -sum_k q_k log p_k, where q = reader vote distribution.
        # PL: Miękka entropia krzyżowa: -sum_k q_k log p_k, gdzie q = rozkład głosów lekarzy.
        return -(batch["votes"] * F.log_softmax(out, dim=1)).sum(dim=1).mean()
    if objective == "hard":
        mask = ~torch.isnan(batch["naive"])               # drop mean = 3 lesions / PL: pomijamy zmiany ze średnią 3
        if mask.sum() == 0:
            return out.sum() * 0.0
        return F.binary_cross_entropy_with_logits(out[mask, 0], batch["naive"][mask])
    raise ValueError(f"Unknown objective: {objective}")


def to_predictions(objective: str, out: torch.Tensor) -> dict[str, torch.Tensor]:
    """Convert raw outputs into the shared prediction format (pred_mean, optional prob_malignant / pred_p1..5).

    PL: Zamienia surowe wyjścia na wspólny format predykcji (pred_mean, opcjonalnie prob_malignant / pred_p1..5).
    """
    out = out.float()
    if objective == "regression":
        return {"pred_mean": 1 + 4 * torch.sigmoid(out[:, 0])}
    if objective == "soft":
        p = F.softmax(out, dim=1)
        preds = {"pred_mean": (p * LEVELS.to(p.device)).sum(dim=1)}   # expected rating / PL: oczekiwana ocena
        # Probability that a reader rates the lesion as suspicious (4 or 5) – used for Brier / ECE on the binary subset.
        # PL: Prawdopodobieństwo, że lekarz oceni zmianę jako podejrzaną (4 lub 5) – do Brier / ECE na podzbiorze binarnym.
        preds["prob_malignant"] = p[:, 3] + p[:, 4]
        preds.update({f"pred_p{k + 1}": p[:, k] for k in range(5)})
        return preds
    if objective == "hard":
        prob = torch.sigmoid(out[:, 0])
        # A binary model has no rating scale; 1 + 4p keeps the ranking (for Spearman / AUC) on the 1-5 range.
        # PL: Model binarny nie ma skali ocen; 1 + 4p zachowuje kolejność (dla Spearmana / AUC) na skali 1-5.
        return {"pred_mean": 1 + 4 * prob, "prob_malignant": prob}
    raise ValueError(f"Unknown objective: {objective}")
