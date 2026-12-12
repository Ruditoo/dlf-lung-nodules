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


class ResBlock3D(nn.Module):
    """3D residual block (lab 4 ResidualBlock in 3D): conv-BN-ReLU-conv-BN + shortcut, then ReLU.

    PL: Blok rezydualny 3D (ResidualBlock z lab 4 w wersji 3D): conv-BN-ReLU-conv-BN + skrót, potem ReLU.
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.ReLU(inplace=True),
            nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
        )
        # 1x1x1 convolution on the shortcut when the shape changes.
        # PL: Splot 1x1x1 na skrócie, gdy zmienia się kształt.
        self.shortcut = (nn.Identity() if stride == 1 and c_in == c_out else
                         nn.Sequential(nn.Conv3d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm3d(c_out)))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.body(x) + self.shortcut(x))


class Small3DCNN(nn.Module):
    """Small 3D ResNet trained from scratch on a 32^3 crop: 32^3 -> 16^3 -> 8^3 -> 4^3, global average pooling, head.

    There are no widely used ImageNet-like weights for 3D CT, hence training from scratch (~4 M parameters).
    PL: Mały 3D ResNet uczony od zera na wycinku 32^3: 32^3 -> 16^3 -> 8^3 -> 4^3, global average pooling, głowa.
    PL: Dla 3D CT nie ma powszechnie używanych wag typu ImageNet, dlatego uczymy od zera (~4 mln parametrów).
    """

    def __init__(self, out_dim: int, widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, widths[0], 3, padding=1, bias=False),
                                  nn.BatchNorm3d(widths[0]), nn.ReLU(inplace=True))
        layers, c_in = [], widths[0]
        for i, c_out in enumerate(widths):
            layers.append(ResBlock3D(c_in, c_out, stride=1 if i == 0 else 2))
            c_in = c_out
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Linear(c_in, out_dim)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        # Embedding after global average pooling (for UMAP / t-SNE).
        # PL: Embedding po global average pooling (do UMAP / t-SNE).
        return self.pool(self.layers(self.stem(x))).flatten(1)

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
    if cfg["representation"] == "3d":
        return Small3DCNN(out_dim)
    raise ValueError(f"Unknown representation: {cfg['representation']}")
