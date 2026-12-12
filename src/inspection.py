"""Model inspection (Stage 5): Grad-CAM, embeddings and probes, all on OUT-OF-FOLD development data.

Every development lesion is explained by the CV model that never saw it during training (the model of its fold),
so no inspection result depends on training-set memorisation and the test set is left untouched
(it is used only for the final metrics in src/final_eval.py).

Grad-CAM (Selvaraju et al., 2017): take the feature maps A_k of a convolutional layer, weight each map by the average
gradient of the output with respect to it (alpha_k = mean over pixels of d y / d A_k), sum the weighted maps and keep
the positive part: CAM = ReLU(sum_k alpha_k A_k). Bright regions are those whose features increase the prediction.
Here the explained output is the predicted malignancy rating (for every objective), computed with captum.

PL: Inspekcja modelu na danych deweloperskich "poza foldem": każdą zmianę wyjaśnia model z CV, który jej nie widział.
PL: Grad-CAM: mapy cech warstwy splotowej ważone średnim gradientem wyjścia po każdej mapie, suma, część dodatnia.
PL: Jasne miejsca = cechy, które podnoszą przewidywaną ocenę złośliwości.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.final_eval import best_checkpoint, load_model, make_dataset, prepare_dev_test
from src.losses import OUT_DIM, to_predictions
from src.models import build_model
from src.train import output_root


class RatingOutput(nn.Module):
    """Wrap a network so that it returns one number per lesion: the predicted rating (probability for 'hard').

    PL: Opakowanie sieci zwracające jedną liczbę na zmianę: przewidywaną ocenę (prawdopodobieństwo dla 'hard').
    """

    def __init__(self, net: nn.Module, objective: str):
        super().__init__()
        self.net, self.objective = net, objective

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred = to_predictions(self.objective, self.net(x))
        key = "prob_malignant" if self.objective == "hard" else "pred_mean"
        return pred[key][:, None]


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------

def gradcam(net: nn.Module, objective: str, x: torch.Tensor, layer: str = "layer4") -> np.ndarray:
    """Grad-CAM maps (B, H, W) of the predicted rating, upsampled to the input size and scaled to [0, 1] per image.

    PL: Mapy Grad-CAM (B, H, W) przewidywanej oceny, przeskalowane do rozmiaru wejścia i do [0, 1] dla każdego obrazu.
    """
    from captum.attr import LayerAttribution, LayerGradCam

    model = RatingOutput(net, objective).eval()
    target_layer = getattr(net.backbone, layer)
    cam = LayerGradCam(model, target_layer).attribute(x, target=0, relu_attributions=True)
    cam = LayerAttribution.interpolate(cam, tuple(x.shape[-2:]), interpolate_mode="bilinear")[:, 0]
    cam = cam.detach().clamp(min=0)
    peak = cam.flatten(1).max(dim=1).values.clamp(min=1e-12)[:, None, None]
    return (cam / peak).cpu().numpy()


def lesion_disk(diameter_mm: float, crop_mm: int, size: int) -> np.ndarray:
    """Boolean mask of a disk with the lesion's diameter centred in the input image (approximate lesion outline).

    PL: Maska koła o średnicy zmiany na środku obrazu wejściowego (przybliżony obrys zmiany).
    """
    px_per_mm = size / crop_mm
    yy, xx = np.mgrid[:size, :size]
    centre = (size - 1) / 2
    return (yy - centre) ** 2 + (xx - centre) ** 2 <= (diameter_mm / 2 * px_per_mm) ** 2


def attention_stats(cams: np.ndarray, diameters: np.ndarray, crop_mm: int) -> pd.DataFrame:
    """Where is the Grad-CAM mass? Share inside the lesion disk, concentration and offset of the centre of mass.

    concentration = share of CAM mass inside the disk / share of the image covered by the disk
    (1 = no preference for the lesion, > 1 = attention concentrated on the lesion).
    PL: Gdzie jest "masa" Grad-CAM? Udział wewnątrz koła zmiany, koncentracja (udział / pole koła; 1 = brak
    PL: preferencji dla zmiany, > 1 = uwaga skupiona na zmianie) i przesunięcie środka masy od środka zmiany.
    """
    size = cams.shape[-1]
    yy, xx = np.mgrid[:size, :size]
    centre, mm_per_px = (size - 1) / 2, crop_mm / size
    rows = []
    for cam, d in zip(cams, diameters):
        disk = lesion_disk(d, crop_mm, size)
        total = cam.sum()
        if total <= 0:   # the map can be empty if no feature increases the output / PL: mapa może być pusta
            rows.append({"cam_in_lesion": np.nan, "lesion_area": disk.mean(), "concentration": np.nan,
                         "com_offset_mm": np.nan, "peak_in_lesion": np.nan})
            continue
        share = cam[disk].sum() / total
        cy, cx = (cam * yy).sum() / total, (cam * xx).sum() / total
        peak = np.unravel_index(cam.argmax(), cam.shape)
        rows.append({"cam_in_lesion": share, "lesion_area": disk.mean(), "concentration": share / disk.mean(),
                     "com_offset_mm": np.hypot(cy - centre, cx - centre) * mm_per_px,
                     "peak_in_lesion": bool(disk[peak])})
    return pd.DataFrame(rows)


def oof_gradcam(cfg: dict, layer: str = "layer4", batch_size: int = 64, random_weights: bool = False) -> pd.DataFrame:
    """Grad-CAM statistics for every development lesion, each explained by its own fold's model.

    random_weights=True: the same architecture with random (untrained) weights instead of the trained model.
    This is the model-randomisation sanity check of Adebayo et al. (2018): the lesion is bright and in the centre,
    so even an untrained network may "look" at it; only attention ABOVE this reference is learned.
    PL: Statystyki Grad-CAM dla każdej zmiany deweloperskiej, wyjaśnianej przez model z jej foldu.
    PL: random_weights=True: ta sama architektura z losowymi wagami (test "randomizacji modelu", Adebayo i in. 2018):
    PL: zmiana jest jasna i w środku, więc nawet nieuczona sieć może na nią "patrzeć"; wyuczone jest tylko to,
    PL: co ponad ten poziom odniesienia.
    """
    if cfg["representation"] != "2.5d":
        raise NotImplementedError("Grad-CAM statistics are implemented for the 2.5D model.")
    dev, _, arrays = prepare_dev_test(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = []
    for k in sorted(dev["fold"].unique()):
        if random_weights:
            torch.manual_seed(1000 + k)
            net = build_model(cfg, OUT_DIM[cfg["objective"]], pretrained=False).eval().to(device)
        else:
            net = load_model(cfg, best_checkpoint(output_root() / "models" / cfg["experiment"] / f"fold{k}")).net.to(device)
        table = dev[dev["fold"] == k].reset_index(drop=True)
        loader = DataLoader(make_dataset(cfg, arrays, table), batch_size=batch_size, shuffle=False)
        cams = np.concatenate([gradcam(net, cfg["objective"], b["x"].to(device), layer) for b in loader])
        stats = attention_stats(cams, table["diameter_mm"].to_numpy(), cfg["crop_size"])
        stats.insert(0, "lesion_id", table["lesion_id"].to_numpy())
        stats["fold"] = k
        parts.append(stats)
    out = pd.concat(parts, ignore_index=True)
    out["layer"] = layer
    return out


def examples_with_cams(cfg: dict, lesion_ids: list[str], layer: str = "layer4") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Input images (B, 3, H, W) and Grad-CAM maps (B, H, W) of selected development lesions (out-of-fold models).

    PL: Obrazy wejściowe (B, 3, H, W) i mapy Grad-CAM (B, H, W) wybranych zmian deweloperskich (modele spoza foldu).
    """
    dev, _, arrays = prepare_dev_test(cfg)
    table = dev.set_index("lesion_id").loc[lesion_ids].reset_index()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images, cams = [], []
    for i, row in table.iterrows():
        net = load_model(cfg, best_checkpoint(output_root() / "models" / cfg["experiment"] / f"fold{row['fold']}")).net
        x = make_dataset(cfg, arrays, table.iloc[[i]].reset_index(drop=True))[0]["x"][None]
        images.append(x[0].numpy())
        cams.append(gradcam(net.to(device), cfg["objective"], x.to(device), layer)[0])
    return np.stack(images), np.stack(cams), table


# ---------------------------------------------------------------------------
# Embeddings
# PL: Embeddingi
# ---------------------------------------------------------------------------

@torch.inference_mode()
def oof_embeddings(cfg: dict, batch_size: int = 128) -> dict[int, tuple[pd.DataFrame, np.ndarray]]:
    """512-d embeddings (after global average pooling) of every development lesion from its own fold's model.

    Each fold model has its own embedding space, so the result is kept per fold: {fold: (table, embeddings)}.
    PL: 512-wymiarowe embeddingi (po global average pooling) każdej zmiany deweloperskiej z modelu jej foldu.
    PL: Każdy model ma własną przestrzeń embeddingów, więc wynik trzymamy osobno dla foldu.
    """
    dev, _, arrays = prepare_dev_test(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for k in sorted(dev["fold"].unique()):
        net = load_model(cfg, best_checkpoint(output_root() / "models" / cfg["experiment"] / f"fold{k}")).net.to(device)
        table = dev[dev["fold"] == k].reset_index(drop=True)
        loader = DataLoader(make_dataset(cfg, arrays, table), batch_size=batch_size, shuffle=False)
        emb = np.concatenate([net.features(b["x"].to(device)).float().cpu().numpy() for b in loader])
        out[k] = (table, emb)
    return out


def project_2d(emb: np.ndarray, method: str = "tsne", seed: int = 42) -> np.ndarray:
    """2-D projection of standardised embeddings with t-SNE (scikit-learn) or UMAP (umap-learn).

    PL: Rzut 2D standaryzowanych embeddingów metodą t-SNE (scikit-learn) albo UMAP (umap-learn).
    """
    z = StandardScaler().fit_transform(emb)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(z)
    if method == "umap":
        import umap
        return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(z)
    raise ValueError(method)


def knn_probe(emb: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str, k: int = 15, n_splits: int = 5,
              seed: int = 42) -> float:
    """How well a property can be read from the embedding: k-nearest-neighbour probe with patient-grouped CV.

    kind = "regression" -> Spearman correlation of out-of-sample predictions; "classification" -> AUC.
    A score near 0 (Spearman) or 0.5 (AUC) means the property is not encoded in the representation.
    PL: Jak dobrze daną cechę da się odczytać z embeddingu: sonda k najbliższych sąsiadów z CV grupowaną po
    PL: pacjencie. Spearman (regresja) lub AUC (klasyfikacja); ~0 / ~0.5 = cecha nie jest zakodowana.
    """
    ok = ~pd.isna(y)
    emb, y, groups = emb[ok], np.asarray(y)[ok], np.asarray(groups)[ok]
    pred = np.zeros(len(y), dtype=float)
    for tr, te in GroupKFold(n_splits=n_splits).split(emb, y, groups):
        if kind == "regression":
            model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))
            pred[te] = model.fit(emb[tr], y[tr]).predict(emb[te])
        else:
            model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
            pred[te] = model.fit(emb[tr], y[tr].astype(int)).predict_proba(emb[te])[:, 1]
    if kind == "regression":
        return float(spearmanr(pred, y).statistic)
    return float(roc_auc_score(y.astype(int), pred))


def residual_after_diameter(table: pd.DataFrame) -> np.ndarray:
    """Mean rating minus its linear prediction from log-diameter: the part of the rating that size does not explain.

    PL: Średnia ocena minus jej liniowa predykcja z log-średnicy: ta część oceny, której rozmiar nie wyjaśnia.
    """
    x = np.log(table["diameter_mm"].to_numpy())
    y = table["mal_mean"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    return y - (slope * x + intercept)
