import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Gating Mechanism 1 (Original): Temperature-Scaled Sigmoid Gate
# ---------------------------------------------------------------------------

class SigmoidGate(nn.Module):
    """
    Continuous sigmoid gate: the original gating mechanism.
    
    Learned gate_scores are passed through a temperature-scaled sigmoid.
    The L1 penalty on the resulting activations pushes them toward zero
    during training, inducing structural sparsity.

    Args:
        num_gates (int): Number of scalar gates to learn.
        temperature (float): Sigmoid sharpness multiplier. Higher values
            accelerate saturation toward binary (0/1) states.
    """
    def __init__(self, num_gates: int, temperature: float = 5.0) -> None:
        super().__init__()
        self.temperature = temperature
        self.gate_scores = nn.Parameter(torch.empty(num_gates))
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)

    def forward(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores * self.temperature)

    def extra_repr(self) -> str:
        return f"num_gates={self.gate_scores.numel()}, temperature={self.temperature}"


# ---------------------------------------------------------------------------
# Gating Mechanism 2: Straight-Through Estimator (STE) Hard Gate
# ---------------------------------------------------------------------------

class _STEFunction(torch.autograd.Function):
    """
    Straight-Through Estimator: hard binary gate in the forward pass,
    identity gradient in the backward pass. This allows truly discrete
    0/1 gating while keeping end-to-end differentiability.

    Forward:  gate = 1 if sigmoid(score) >= 0.5 else 0
    Backward: d_gate / d_score = d_sigmoid / d_score  (straight-through)
    """
    @staticmethod
    def forward(ctx, scores, temperature):
        gates_soft = torch.sigmoid(scores * temperature)
        ctx.save_for_backward(gates_soft)
        return (gates_soft >= 0.5).float()

    @staticmethod
    def backward(ctx, grad_output):
        gates_soft, = ctx.saved_tensors
        # Straight-through: pass gradient through the soft sigmoid
        grad_scores = grad_output * gates_soft * (1.0 - gates_soft)
        return grad_scores, None


class STEGate(nn.Module):
    """
    Straight-Through Estimator (STE) hard gate.

    Unlike the sigmoid gate which keeps weights partially alive (e.g., 0.3),
    this gate produces truly binary forward-pass activations: each weight is
    either *fully active* (1.0) or *fully dead* (0.0). The backward pass 
    uses the STE approximation to remain differentiable.

    This mechanism is widely used in model quantization and structured
    pruning of transformers (e.g., SparseGPT, LLM-Pruner).

    Args:
        num_gates (int): Number of scalar gates to learn.
        temperature (float): Controls the sharpness of the soft surrogate
            used in the backward pass.
    """
    def __init__(self, num_gates: int, temperature: float = 5.0) -> None:
        super().__init__()
        self.temperature = temperature
        self.gate_scores = nn.Parameter(torch.empty(num_gates))
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)

    def forward(self) -> torch.Tensor:
        return _STEFunction.apply(self.gate_scores, self.temperature)

    def extra_repr(self) -> str:
        return f"num_gates={self.gate_scores.numel()}, temperature={self.temperature}, type=STE"


# ---------------------------------------------------------------------------
# Gating Mechanism 3: Hard Concrete Distribution Gate
# ---------------------------------------------------------------------------

class HardConcreteGate(nn.Module):
    """
    Hard Concrete (L0) gate based on Louizos et al. (2018).

    Samples from a stretched, rectified concrete distribution that places
    probability mass at *exactly 0 and exactly 1*, enabling principled
    Bayesian model compression. The L0 penalty directly regularizes the
    *expected number of non-zero parameters* rather than their magnitude.

    The distribution is parameterized by log_alpha (location) and uses
    fixed stretch parameters beta, zeta, gamma per the original paper.
    During inference (eval mode), the gate is deterministically rounded.

    Reference:
        Louizos, C., Welling, M., & Kingma, D.P. (2018).
        "Learning Sparse Neural Networks through L0 Regularization."
        ICLR 2018. https://arxiv.org/abs/1712.01312

    Args:
        num_gates (int): Number of scalar gates to learn.
        temperature (float): Concrete relaxation temperature (beta). 
            Lower = closer to discrete distribution.
        zeta (float): Upper stretch bound of the concrete distribution.
        gamma (float): Lower stretch bound (negative).
    """
    def __init__(self, num_gates: int, temperature: float = 0.66,
                 zeta: float = 1.1, gamma: float = -0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.zeta = zeta
        self.gamma = gamma
        # log_alpha parameterizes the location of the distribution
        self.log_alpha = nn.Parameter(torch.empty(num_gates))
        nn.init.normal_(self.log_alpha, mean=0.0, std=0.01)

    def forward(self) -> torch.Tensor:
        if self.training:
            # Sample uniform noise for the concrete relaxation
            u = torch.zeros_like(self.log_alpha).uniform_().clamp(1e-8, 1 - 1e-8)
            # Concrete sample in (0, 1)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + self.log_alpha) / self.temperature)
            # Stretch to (gamma, zeta) and apply hard-sigmoid clamp to [0, 1]
            s_bar = s * (self.zeta - self.gamma) + self.gamma
            z = s_bar.clamp(0.0, 1.0)
        else:
            # Deterministic inference: round via sigmoid of log_alpha
            z = torch.sigmoid(self.log_alpha).clamp(0.0, 1.0)
        return z

    def l0_penalty(self) -> torch.Tensor:
        """
        Expected L0 norm: probability that each gate is non-zero.
        Minimizing this directly regularizes the count of active connections.
        """
        return torch.sigmoid(self.log_alpha - self.temperature * math.log(-self.gamma / self.zeta)).sum()

    def extra_repr(self) -> str:
        return (f"num_gates={self.log_alpha.numel()}, temperature={self.temperature}, "
                f"zeta={self.zeta}, gamma={self.gamma}, type=HardConcrete")


# ---------------------------------------------------------------------------
# Unified Prunable Linear Layer
# ---------------------------------------------------------------------------

_GATE_TYPES = {
    "sigmoid":       SigmoidGate,
    "ste":           STEGate,
    "hard_concrete": HardConcreteGate,
}


class PrunableLinear(nn.Module):
    """
    A linear layer with a pluggable learned structural gate.

    Supports three gating mechanisms selectable at construction time:
      - ``"sigmoid"``      : Temperature-scaled continuous sigmoid (original)
      - ``"ste"``          : Straight-Through Estimator hard binary gate
      - ``"hard_concrete"``: Hard Concrete (L0) Bayesian gate

    in every case, individual *output neurons* (rows of the weight matrix)
    share a single scalar gate — i.e., the gating is **neuron-level** rather
    than weight-level. This models structured pruning: entire neurons are
    either active or severed, making the resulting sparse network executable
    without sparse kernel support.

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool): Whether to include a learnable bias.
        gate_type (str): One of ``"sigmoid"``, ``"ste"``, ``"hard_concrete"``.
        temperature (float): Passed to the selected gate module.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 gate_type: str = "sigmoid", temperature: float = 5.0) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gate_type = gate_type

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        # Neuron-level gate: one scalar per output neuron
        gate_cls = _GATE_TYPES.get(gate_type)
        if gate_cls is None:
            raise ValueError(f"Unknown gate_type '{gate_type}'. Choose from {list(_GATE_TYPES)}")
        
        gate_kwargs = {"num_gates": out_features}
        if gate_type in ("sigmoid", "ste"):
            gate_kwargs["temperature"] = temperature
        elif gate_type == "hard_concrete":
            gate_kwargs["temperature"] = 0.66  # standard from paper

        self.gate = gate_cls(**gate_kwargs)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Kaiming uniform for weights; uniform for bias (PyTorch default)."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the learned neuron gate to each output row, then computes
        the sparse linear transformation.

        The gate vector has shape (out_features,) and is broadcast across
        weights: pruned_weight[i] = weight[i] * gate[i]
        """
        gates = self.gate()                          # (out_features,)
        pruned_weight = self.weight * gates.unsqueeze(1)  # (out_features, in_features)
        return F.linear(x, pruned_weight, self.bias)

    def get_gate_values(self) -> torch.Tensor:
        """Returns the current gate activations (detached, no grad)."""
        with torch.no_grad():
            return self.gate().detach()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"gate_type='{self.gate_type}'")


# ---------------------------------------------------------------------------
# Prunable Convolutional Layer (channel-wise gating)
# ---------------------------------------------------------------------------

class PrunableConv2d(nn.Module):
    """
    A Conv2d layer with channel-level structural gating.

    Each *output channel* (filter) has a single learnable gate scalar.
    When the gate is near zero, the entire output channel is suppressed —
    equivalent to removing that filter, which yields real inference speedup
    via reduced feature map computation.

    This form of pruning is standard in structured CNN compression and
    compatible with hardware acceleration without sparse kernel support.

    Args:
        in_channels (int): Input channels.
        out_channels (int): Output channels (one gate per channel).
        kernel_size (int): Convolutional kernel size.
        stride (int): Convolution stride.
        padding (int): Zero-padding added to both sides.
        gate_type (str): Gating mechanism — same options as PrunableLinear.
        temperature (float): Gate temperature parameter.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, gate_type: str = "sigmoid",
                 temperature: float = 5.0) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.gate_type = gate_type

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)

        gate_cls = _GATE_TYPES.get(gate_type)
        if gate_cls is None:
            raise ValueError(f"Unknown gate_type '{gate_type}'.")

        gate_kwargs = {"num_gates": out_channels}
        if gate_type in ("sigmoid", "ste"):
            gate_kwargs["temperature"] = temperature
        elif gate_type == "hard_concrete":
            gate_kwargs["temperature"] = 0.66

        self.gate = gate_cls(**gate_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convolves input, then applies channel-level gate mask to output feature maps.
        """
        out = self.conv(x)                              # (B, C_out, H, W)
        gates = self.gate()                             # (C_out,)
        return out * gates.view(1, -1, 1, 1)            # broadcast across spatial dims

    def get_gate_values(self) -> torch.Tensor:
        with torch.no_grad():
            return self.gate().detach()

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
                f"gate_type='{self.gate_type}'")
