"""Networks as plain nn.Module classes (wrapped by the LightningModule in src/lit_module.py).

PL: Sieci jako zwykłe klasy nn.Module (opakowane przez LightningModule w src/lit_module.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet2p5D(nn.Module):
    """2.5D model: the three orthogonal planes are fed as the 3 input channels of a 2D ResNet18.

    With pretrained=True the backbone starts from ImageNet weights (transfer learning, lab 4),
    so the input must be normalized with ImageNet statistics.
    PL: Model 2.5D: trzy prostopadłe przekroje podajemy jako 3 kanały wejściowe 2D ResNet18.
    PL: Przy pretrained=True szkielet startuje z wag ImageNet (transfer learning, lab 4),
    PL: więc wejście normalizujemy statystykami ImageNet.
    """

    def __init__(self, out_dim: int, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        n_features = self.backbone.fc.in_features      # 512 for ResNet18 / PL: 512 dla ResNet18
        self.backbone.fc = nn.Identity()               # keep the 512-d embedding / PL: zostawiamy 512-wymiarowy embedding
        self.head = nn.Linear(n_features, out_dim)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        # Embedding after global average pooling (used later for UMAP / t-SNE).
        # PL: Embedding po global average pooling (później do UMAP / t-SNE).
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(cfg: dict, out_dim: int, pretrained: bool | None = None) -> nn.Module:
    """Create the network described by the experiment config.

    PL: Tworzy sieć opisaną w konfiguracji eksperymentu.
    """
    if pretrained is None:
        pretrained = cfg.get("pretrained", True)
    if cfg["representation"] == "2.5d":
        return ResNet2p5D(out_dim, pretrained=pretrained)
    raise ValueError(f"Unknown representation: {cfg['representation']}")
