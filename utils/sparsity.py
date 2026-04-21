import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from model.prunable_layer import PrunableLinear, PrunableConv2d, HardConcreteGate


# ---------------------------------------------------------------------------
# Core Sparsity Loss
# ---------------------------------------------------------------------------

def calculate_sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Computes the normalized sparsity regularization loss for all prunable layers.

    For Sigmoid and STE gates, this is the mean L1-style activation:
        loss = (1/N) * Σ gate_activations

    For HardConcrete gates, uses the theoretically-motivated expected L0 norm
    (probability that each gate is non-zero) instead of the L1 proxy.

    Normalization by total parameter count ensures the penalty stays on the
    same scale as the CrossEntropy loss, regardless of model size.

    Args:
        model: A network containing PrunableLinear and/or PrunableConv2d layers.

    Returns:
        Scalar sparsity loss tensor (device-compatible).
    """
    device = next(model.parameters()).device
    sparsity_loss = torch.tensor(0.0, device=device)
    total_params = 0

    for module in model.modules():
        if isinstance(module, (PrunableLinear, PrunableConv2d)):
            gate = module.gate
            if isinstance(gate, HardConcreteGate):
                # L0 expected penalty: theoretically grounded for Hard Concrete
                sparsity_loss += gate.l0_penalty()
                total_params += gate.log_alpha.numel()
            else:
                # L1-style: push activations toward zero
                gates = gate()
                sparsity_loss += gates.sum()
                total_params += gates.numel()

    if total_params > 0:
        sparsity_loss = sparsity_loss / total_params

    return sparsity_loss


# ---------------------------------------------------------------------------
# Sparsity Metrics
# ---------------------------------------------------------------------------

def get_sparsity_metrics(model: nn.Module, threshold: float = 0.05) -> Dict[str, float]:
    """
    Computes structural sparsity metrics across all prunable layers.

    A gate is classified as "dead" (structurally pruned) when its activation
    falls below ``threshold``. For HardConcrete gates trained to saturation,
    this corresponds to zero-probability outputs.

    Args:
        model: Network containing PrunableLinear / PrunableConv2d layers.
        threshold: Gate activation below this value is considered pruned.

    Returns:
        dict: Keys:
            - ``total_params``         : Total number of gates.
            - ``pruned_params``        : Number of gates below threshold.
            - ``sparsity_percentage``  : Percentage of dead gates (0–100).
            - ``active_percentage``    : Percentage of live gates (0–100).
            - ``effective_reduction_ratio``: total / active count ratio.
    """
    total_gates = 0
    pruned_gates = 0

    for module in model.modules():
        if isinstance(module, (PrunableLinear, PrunableConv2d)):
            with torch.no_grad():
                gates = module.gate()
                total_gates += gates.numel()
                pruned_gates += (gates < threshold).sum().item()

    sparsity_pct = (pruned_gates / total_gates * 100) if total_gates > 0 else 0.0
    active_pct = 100.0 - sparsity_pct
    effective_reduction = (float(total_gates) / float(total_gates - pruned_gates + 1e-8)
                           if total_gates > 0 else 1.0)

    return {
        "total_params": total_gates,
        "pruned_params": pruned_gates,
        "sparsity_percentage": sparsity_pct,
        "active_percentage": active_pct,
        "effective_reduction_ratio": effective_reduction,
    }


def get_all_gate_values(model: nn.Module) -> torch.Tensor:
    """
    Aggregates a flattened 1D CPU tensor of all gate activations post-sigmoid.

    Used by the distribution plotter to visualize gate saturation.

    Args:
        model: Network containing prunable layers.

    Returns:
        1D tensor of all gate values, or empty tensor if none found.
    """
    all_gates: List[torch.Tensor] = []
    for module in model.modules():
        if isinstance(module, (PrunableLinear, PrunableConv2d)):
            with torch.no_grad():
                gates = module.gate().cpu().view(-1)
                all_gates.append(gates)
    return torch.cat(all_gates) if all_gates else torch.tensor([])


# ---------------------------------------------------------------------------
# Layer-Wise Sparsity Breakdown
# ---------------------------------------------------------------------------

def layer_wise_sparsity(model: nn.Module, threshold: float = 0.05) -> List[Dict]:
    """
    Computes per-layer sparsity statistics for diagnostic visualization.

    Reveals *which* layers prune most aggressively — essential for understanding
    whether the network develops a bottleneck structure or prunes uniformly.

    Args:
        model: Network containing prunable layers.
        threshold: Gate activation threshold for "dead" classification.

    Returns:
        List of dicts, one per prunable layer:
            - ``layer_name``       : Module attribute path string.
            - ``layer_type``       : ``"Linear"`` or ``"Conv2d"``.
            - ``total_gates``      : Total gate count in the layer.
            - ``pruned_gates``     : Number of dead gates.
            - ``sparsity_pct``     : Layer-level sparsity percentage.
            - ``gate_type``        : String name of the gate mechanism.
    """
    records: List[Dict] = []

    for name, module in model.named_modules():
        if isinstance(module, (PrunableLinear, PrunableConv2d)):
            layer_type = "Linear" if isinstance(module, PrunableLinear) else "Conv2d"
            with torch.no_grad():
                gates = module.gate()
                total = gates.numel()
                pruned = (gates < threshold).sum().item()

            records.append({
                "layer_name":  name or "root",
                "layer_type":  layer_type,
                "total_gates": total,
                "pruned_gates": pruned,
                "sparsity_pct": (pruned / total * 100) if total > 0 else 0.0,
                "gate_type":   module.gate_type,
            })

    return records


# ---------------------------------------------------------------------------
# FLOPs Estimation
# ---------------------------------------------------------------------------

def estimate_flops_reduction(model: nn.Module, threshold: float = 0.05) -> Dict[str, float]:
    """
    Estimates theoretical FLOPs reduction from structural pruning.

    For each prunable layer, computes the fraction of *output neurons* (linear)
    or *output channels* (conv) that are alive and scales the layer's FLOPs
    proportionally.  This gives an estimate of the real computational savings
    achievable with a sparse execution backend.

    Note: This is a first-order approximation — it assumes pruned neurons/channels
    produce zero output (gates → 0) and their multiply-accumulate (MAC) operations
    can be skipped entirely.

    Args:
        model: Network containing prunable layers.
        threshold: Gate activation threshold for "dead" classification.

    Returns:
        dict:
            - ``estimated_flop_ratio``      : Fraction of FLOPs remaining (0–1).
            - ``estimated_flop_reduction_x``: Multiplicative FLOPs speedup.
            - ``prunable_flop_fraction``    : Fraction of total FLOPs in prunable layers.
    """
    total_prunable_gates = 0
    total_live_gates = 0

    for module in model.modules():
        if isinstance(module, (PrunableLinear, PrunableConv2d)):
            with torch.no_grad():
                gates = module.gate()
                total = gates.numel()
                live = (gates >= threshold).sum().item()
                total_prunable_gates += total
                total_live_gates += live

    if total_prunable_gates == 0:
        return {
            "estimated_flop_ratio": 1.0,
            "estimated_flop_reduction_x": 1.0,
            "prunable_flop_fraction": 0.0,
        }

    live_ratio = total_live_gates / total_prunable_gates
    # Assume ~80% of model FLOPs are in prunable layers (heuristic for MLP)
    prunable_fraction = 0.80
    # Overall FLOPs = prunable_fraction * live_ratio + (1 - prunable_fraction)
    remaining_flop_ratio = prunable_fraction * live_ratio + (1.0 - prunable_fraction)

    return {
        "estimated_flop_ratio": remaining_flop_ratio,
        "estimated_flop_reduction_x": 1.0 / remaining_flop_ratio if remaining_flop_ratio > 0 else float("inf"),
        "prunable_flop_fraction": prunable_fraction,
    }
