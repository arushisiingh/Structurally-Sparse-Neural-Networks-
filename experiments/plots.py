import os
import sys
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd

# Allow running from project root or experiments/ directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.network import SelfPruningNet, ConvPruningNet
from utils.sparsity import get_all_gate_values, layer_wise_sparsity


# ---------------------------------------------------------------------------
# Shared Style
# ---------------------------------------------------------------------------

PALETTE = {
    "baseline": "#4c566a",
    "low":      "#5e81ac",
    "mid":      "#ebcb8b",
    "high":     "#bf616a",
    "accent":   "#a3be8c",
}
LAMBDA_COLORS = [PALETTE["low"], PALETTE["mid"], PALETTE["high"]]

def set_style():
    """Configures a clean, publication-quality Seaborn/Matplotlib theme."""
    sns.set_theme(style="whitegrid", context="paper", palette="muted")
    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "font.size":         11,
        "axes.labelsize":    12,
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.fontsize":   10,
        "legend.framealpha": 0.85,
        "figure.titlesize":  15,
        "figure.titleweight":"bold",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "grid.alpha":        0.45,
        "grid.linestyle":    "--",
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
    })


# ---------------------------------------------------------------------------
# Plot 1: Gate Activation Distributions (original, extended)
# ---------------------------------------------------------------------------

def plot_gate_distributions(lambdas=None, models_dir="experiments/models",
                             output_dir="experiments", arch="mlp", gate_type="sigmoid"):
    """
    Plots the histogram of gate activation values for each lambda configuration.

    A spike at 0 indicates structural neurons severed by the L1/L0 penalty.
    A spike at 1 indicates fully active neurons. The relative heights illustrate
    the gradient of sparsity achieved at each regularization strength.
    """
    if lambdas is None:
        lambdas = [0.001, 0.1, 1.0]

    set_style()
    fig, axes = plt.subplots(1, len(lambdas), figsize=(6 * len(lambdas), 4.5), sharey=False)
    fig.suptitle(
        f"Structural Gate Activation Distributions — {arch.upper()} / {gate_type.capitalize()} Gate",
        y=1.03,
    )

    if len(lambdas) == 1:
        axes = [axes]

    for i, (lam, ax) in enumerate(zip(lambdas, axes)):
        path = os.path.join(models_dir, f"model_{arch}_{gate_type}_lambda_{lam}.pth")
        if not os.path.exists(path):
            # Try legacy naming (original project)
            path = os.path.join(models_dir, f"model_lambda_{lam}.pth")
        if not os.path.exists(path):
            ax.set_title(f"λ = {lam}\n[model not found]")
            ax.text(0.5, 0.5, "No checkpoint", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
            continue

        ModelCls = ConvPruningNet if arch == "conv" else SelfPruningNet
        model = ModelCls(gate_type=gate_type)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()

        gates = get_all_gate_values(model).numpy()
        if len(gates) == 0:
            continue

        dead_pct = (gates < 0.05).mean() * 100
        color = LAMBDA_COLORS[i % len(LAMBDA_COLORS)]

        ax.hist(gates, bins=60, range=(0, 1), color=color, edgecolor="white",
                linewidth=0.4, alpha=0.88)
        ax.axvline(x=0.05, color="#2e3440", linestyle="-.", linewidth=1.2, alpha=0.7)
        ax.text(0.08, ax.get_ylim()[1] * 0.82, f"Dead\n{dead_pct:.1f}%",
                fontsize=9, color="#2e3440", alpha=0.85)

        ax.set_title(f"λ = {lam}  |  Sparsity: {dead_pct:.1f}%")
        ax.set_xlabel("Gate Activation σ(·)")
        if i == 0:
            ax.set_ylabel("Parameter Count")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "gate_distribution.png")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"✅  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 2: Accuracy vs. Sparsity Pareto Frontier
# ---------------------------------------------------------------------------

def plot_pareto_frontier(results_csv="experiments/results.csv",
                          output_dir="experiments"):
    """
    Plots the accuracy–sparsity Pareto frontier across all trained configurations.

    This is the key research visualization: each point represents one (λ, gate_type)
    configuration. Points closer to the top-right are Pareto-optimal, achieving
    high accuracy with high sparsity. The baseline anchors the left edge.
    """
    if not os.path.exists(results_csv):
        print(f"[Pareto] results.csv not found at '{results_csv}'. Run train.py first.")
        return

    set_style()
    df = pd.read_csv(results_csv)

    fig, ax = plt.subplots(figsize=(8, 5.5))

    gate_types = df["gate_type"].unique().tolist()
    colors_map = {"sigmoid": PALETTE["low"], "ste": PALETTE["high"],
                  "hard_concrete": PALETTE["mid"], "none": PALETTE["baseline"]}
    markers_map = {"sigmoid": "o", "ste": "s", "hard_concrete": "^", "none": "D"}

    for gt in gate_types:
        sub = df[df["gate_type"] == gt]
        c = colors_map.get(gt, "#888888")
        m = markers_map.get(gt, "o")
        label = "Baseline (Dense)" if gt == "none" else f"Gate: {gt}"
        ax.scatter(sub["sparsity_pct"], sub["top1_accuracy"],
                   color=c, marker=m, s=90, zorder=4, label=label,
                   edgecolors="white", linewidth=0.7)
        # Annotate λ values
        for _, row in sub.iterrows():
            if gt != "none":
                ax.annotate(f"λ={row['lambda']}", (row["sparsity_pct"], row["top1_accuracy"]),
                            textcoords="offset points", xytext=(6, 4), fontsize=8,
                            color=c, alpha=0.85)

    ax.set_xlabel("Structural Sparsity  [% Dead Neurons]")
    ax.set_ylabel("Top-1 Validation Accuracy  [%]")
    ax.set_title("Accuracy vs. Sparsity Pareto Frontier\n(higher-right = better trade-off)")
    ax.legend(loc="lower left", frameon=True)

    out_path = os.path.join(output_dir, "pareto_frontier.png")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"✅  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 3: Training Curves (Loss + Accuracy over Epochs)
# ---------------------------------------------------------------------------

def plot_training_curves(log_json="experiments/training_log.json",
                          output_dir="experiments"):
    """
    Plots per-epoch training and validation loss/accuracy curves for all runs.

    Uses the structured JSON log written by EpochLogger during train.py.
    Multiple configurations are overlaid in distinct colors for direct comparison.
    """
    if not os.path.exists(log_json):
        print(f"[Curves] training_log.json not found at '{log_json}'. Run train.py first.")
        return

    with open(log_json, "r") as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    configs = df["config"].unique().tolist()

    set_style()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("Training Dynamics — Loss & Top-1 Accuracy per Epoch")

    for idx, cfg in enumerate(configs):
        sub = df[df["config"] == cfg].sort_values("epoch")
        c = color_cycle[idx % len(color_cycle)]
        short_lbl = cfg.split("(")[0].strip()[:40]

        # Loss
        axes[0].plot(sub["epoch"], sub["train_loss"], color=c, linestyle="--",
                     linewidth=1.2, alpha=0.6)
        axes[0].plot(sub["epoch"], sub["val_loss"],   color=c, linestyle="-",
                     linewidth=1.6, label=short_lbl)

        # Accuracy
        axes[1].plot(sub["epoch"], sub["train_top1"], color=c, linestyle="--",
                     linewidth=1.2, alpha=0.6)
        axes[1].plot(sub["epoch"], sub["val_top1"],   color=c, linestyle="-",
                     linewidth=1.6, label=short_lbl)

    for ax, ylabel, title in zip(axes,
                                  ["Cross-Entropy Loss", "Top-1 Accuracy [%]"],
                                  ["Loss Curves (- - train, — val)",
                                   "Accuracy Curves (- - train, — val)"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8, ncol=1)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "training_curves.png")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"✅  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 4: Per-Layer Sparsity Heatmap
# ---------------------------------------------------------------------------

def plot_layer_sparsity_heatmap(lambdas=None, models_dir="experiments/models",
                                  output_dir="experiments", arch="mlp",
                                  gate_type="sigmoid"):
    """
    Heatmap of per-layer sparsity at each lambda value.

    Rows = network layers, columns = lambda values.
    Color intensity shows the dead-gate percentage.
    This reveals whether the optimizer prunes specific layers more aggressively
    (suggesting layer-level redundancy) or distributes pruning uniformly.
    """
    if lambdas is None:
        lambdas = [0.001, 0.1, 1.0]

    set_style()
    matrix_rows = []
    layer_labels = None

    for lam in lambdas:
        path = os.path.join(models_dir, f"model_{arch}_{gate_type}_lambda_{lam}.pth")
        if not os.path.exists(path):
            path = os.path.join(models_dir, f"model_lambda_{lam}.pth")
        if not os.path.exists(path):
            matrix_rows.append([0.0] * (len(layer_labels) if layer_labels else 3))
            continue

        ModelCls = ConvPruningNet if arch == "conv" else SelfPruningNet
        model = ModelCls(gate_type=gate_type)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()

        layer_stats = layer_wise_sparsity(model)
        if layer_labels is None:
            layer_labels = [f"{r['layer_name']}\n({r['layer_type']})" for r in layer_stats]
        matrix_rows.append([r["sparsity_pct"] for r in layer_stats])

    if not layer_labels:
        print("[Heatmap] No models found.")
        return

    data = np.array(matrix_rows)  # (n_lambdas, n_layers)
    fig, ax = plt.subplots(figsize=(max(8, len(layer_labels) * 1.3), 4))

    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_xticks(range(len(layer_labels)))
    ax.set_xticklabels(layer_labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(lambdas)))
    ax.set_yticklabels([f"λ = {l}" for l in lambdas])
    ax.set_title(f"Per-Layer Sparsity Heatmap — {arch.upper()} / {gate_type}")

    for i in range(len(lambdas)):
        for j in range(len(layer_labels)):
            val = data[i, j]
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                    fontsize=9, color="white" if val > 55 else "#2e3440",
                    fontweight="bold")

    plt.colorbar(im, ax=ax, label="Dead Gates [%]", fraction=0.03, pad=0.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "layer_sparsity_heatmap.png")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"✅  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 5: FLOPs Reduction Bar Chart
# ---------------------------------------------------------------------------

def plot_flops_reduction(results_csv="experiments/results.csv",
                          output_dir="experiments"):
    """
    Grouped bar chart comparing estimated FLOPs reduction across all configurations.

    FLOPs reduction is estimated from the fraction of live neurons/channels,
    assuming pruned paths are fully skipped at inference.
    """
    if not os.path.exists(results_csv):
        print(f"[FLOPs] results.csv not found at '{results_csv}'. Run train.py first.")
        return

    set_style()
    df = pd.read_csv(results_csv)
    df = df.sort_values(["gate_type", "lambda"])
    n = len(df)

    fig, ax = plt.subplots(figsize=(max(7, n * 1.1), 5))
    labels = []
    for _, row in df.iterrows():
        if row["gate_type"] == "none":
            labels.append("Baseline")
        else:
            labels.append(f"{row['gate_type']}\nλ={row['lambda']}")

    x = np.arange(n)
    bar_colors = [
        PALETTE["baseline"] if gt == "none"
        else LAMBDA_COLORS[i % 3]
        for i, gt in enumerate(df["gate_type"])
    ]

    bars = ax.bar(x, df["flop_reduction_x"].values, color=bar_colors,
                  edgecolor="white", linewidth=0.8, width=0.62)

    for bar, val in zip(bars, df["flop_reduction_x"].values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}×", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Estimated FLOPs Reduction (×)")
    ax.set_title("Theoretical FLOPs Reduction per Configuration")
    ax.axhline(y=1.0, color="#2e3440", linestyle="--", linewidth=1.0, alpha=0.6,
               label="Baseline (1.0×)")
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "flops_reduction.png")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"✅  Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate all experiment visualizations.")
    parser.add_argument("--arch",      default="mlp",     choices=["mlp", "conv"])
    parser.add_argument("--gate-type", default="sigmoid", choices=["sigmoid", "ste", "hard_concrete"])
    parser.add_argument("--lambdas",   type=float, nargs="+", default=[0.001, 0.1, 1.0])
    parser.add_argument("--output-dir",  default="experiments")
    parser.add_argument("--models-dir",  default="experiments/models")
    args = parser.parse_args()

    print("\n🎨  Generating all experiment visualizations...\n")

    plot_gate_distributions(
        lambdas=args.lambdas, models_dir=args.models_dir,
        output_dir=args.output_dir, arch=args.arch, gate_type=args.gate_type)

    plot_pareto_frontier(
        results_csv=os.path.join(args.output_dir, "results.csv"),
        output_dir=args.output_dir)

    plot_training_curves(
        log_json=os.path.join(args.output_dir, "training_log.json"),
        output_dir=args.output_dir)

    plot_layer_sparsity_heatmap(
        lambdas=args.lambdas, models_dir=args.models_dir,
        output_dir=args.output_dir, arch=args.arch, gate_type=args.gate_type)

    plot_flops_reduction(
        results_csv=os.path.join(args.output_dir, "results.csv"),
        output_dir=args.output_dir)

    print("\n✅  All plots written to:", args.output_dir)
