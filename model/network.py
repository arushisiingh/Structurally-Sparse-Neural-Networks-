import torch
import torch.nn as nn
from typing import List
from .prunable_layer import PrunableLinear, PrunableConv2d


# ---------------------------------------------------------------------------
# MLP Architectures
# ---------------------------------------------------------------------------

class SelfPruningNet(nn.Module):
    """
    Feed-forward MLP with pluggable structural gating on every hidden layer.

    Wraps each hidden layer in a ``PrunableLinear`` module, applying neuron-level
    gate learning. Supports three gating strategies: ``sigmoid``, ``ste``, and
    ``hard_concrete``, selectable at construction time.

    BatchNorm and Dropout stabilize training under dynamic pruning, preventing
    covariate shift as neurons are progressively severed by the gate optimizer.

    Args:
        input_size (int): Flattened input dimension (3072 for CIFAR-10 32×32×3).
        hidden_sizes (List[int]): Width of each hidden layer.
        num_classes (int): Output class count.
        dropout_p (float): Dropout probability post-activation.
        gate_type (str): Gating mechanism — one of ``sigmoid``, ``ste``, ``hard_concrete``.
        temperature (float): Gate sharpness temperature (passed to gate module).
    """
    def __init__(self, input_size: int = 3072, hidden_sizes: List[int] = [1024, 512, 256],
                 num_classes: int = 10, dropout_p: float = 0.3,
                 gate_type: str = "sigmoid", temperature: float = 5.0) -> None:
        super().__init__()
        self.gate_type = gate_type

        self.layers = nn.ModuleList()
        in_features = input_size

        for hidden_size in hidden_sizes:
            self.layers.append(PrunableLinear(in_features, hidden_size,
                                              gate_type=gate_type, temperature=temperature))
            self.layers.append(nn.BatchNorm1d(hidden_size))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(p=dropout_p))
            in_features = hidden_size

        self.output = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        for layer in self.layers:
            x = layer(x)
        return self.output(x)


class BaselineNet(nn.Module):
    """
    Architecturally identical to SelfPruningNet but uses standard nn.Linear
    layers with no gating. Serves as the dense, unpruned control baseline.

    Args:
        input_size (int): Flattened input dimension.
        hidden_sizes (List[int]): Hidden layer widths.
        num_classes (int): Output class count.
        dropout_p (float): Dropout probability.
    """
    def __init__(self, input_size: int = 3072, hidden_sizes: List[int] = [1024, 512, 256],
                 num_classes: int = 10, dropout_p: float = 0.3) -> None:
        super().__init__()

        self.layers = nn.ModuleList()
        in_features = input_size

        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(in_features, hidden_size))
            self.layers.append(nn.BatchNorm1d(hidden_size))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(p=dropout_p))
            in_features = hidden_size

        self.output = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        for layer in self.layers:
            x = layer(x)
        return self.output(x)


# ---------------------------------------------------------------------------
# Convolutional Architecture with Channel-Level Structural Pruning
# ---------------------------------------------------------------------------

class ConvPruningNet(nn.Module):
    """
    A convolutional network with channel-wise learned structural gating.

    Each convolutional block applies a ``PrunableConv2d`` layer — gating is
    at the *output channel* level, meaning entire feature map channels are
    suppressed when their gate converges to zero.  This is structurally
    equivalent to removing complete filters, yielding real FLOPs savings
    on pruned models.

    Architecture:
        Block 1 : PrunableConv2d(3 → 64)  + BN + ReLU + MaxPool(2×2)
        Block 2 : PrunableConv2d(64 → 128) + BN + ReLU + MaxPool(2×2)
        Block 3 : PrunableConv2d(128 → 256) + BN + ReLU + MaxPool(2×2)
        Block 4 : PrunableConv2d(256 → 256) + BN + ReLU
        Classifier: Linear(256×2×2 → 512) + BN + ReLU + Dropout + Linear(512 → 10)

    Args:
        num_classes (int): Output class count.
        dropout_p (float): Classifier dropout probability.
        gate_type (str): Gating mechanism — ``sigmoid``, ``ste``, or ``hard_concrete``.
        temperature (float): Gate temperature parameter.
    """
    def __init__(self, num_classes: int = 10, dropout_p: float = 0.4,
                 gate_type: str = "sigmoid", temperature: float = 5.0) -> None:
        super().__init__()
        self.gate_type = gate_type

        def _block(in_c, out_c, pool=True):
            layers = [
                PrunableConv2d(in_c, out_c, kernel_size=3, padding=1,
                               gate_type=gate_type, temperature=temperature),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2, 2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            _block(3,   64,  pool=True),   # → (B, 64, 16, 16)
            _block(64,  128, pool=True),   # → (B, 128, 8, 8)
            _block(128, 256, pool=True),   # → (B, 256, 4, 4)
            _block(256, 256, pool=True),   # → (B, 256, 2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ConvBaselineNet(nn.Module):
    """
    Convolutional baseline: same architecture as ConvPruningNet but uses
    standard nn.Conv2d layers (no gating) as the dense reference point.

    Args:
        num_classes (int): Output class count.
        dropout_p (float): Classifier dropout probability.
    """
    def __init__(self, num_classes: int = 10, dropout_p: float = 0.4) -> None:
        super().__init__()

        def _block(in_c, out_c, pool=True):
            layers = [
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2, 2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            _block(3,   64,  pool=True),
            _block(64,  128, pool=True),
            _block(128, 256, pool=True),
            _block(256, 256, pool=True),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
