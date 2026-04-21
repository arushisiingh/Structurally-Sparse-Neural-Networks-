import os
import argparse
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import pandas as pd
from tqdm import tqdm

from model.network import SelfPruningNet, BaselineNet, ConvPruningNet, ConvBaselineNet
from utils.sparsity import (calculate_sparsity_loss, get_sparsity_metrics,
                             layer_wise_sparsity, estimate_flops_reduction)
from utils.metrics import AverageMeter, calculate_accuracy, calculate_topk_accuracy, EpochLogger
from utils.early_stopping import EarlyStopping
from utils.lr_schedule import WarmupCosineScheduler

# ---------------------------------------------------------------------------
# Device setup
# ---------------------------------------------------------------------------
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fixes all random seeds for fully reproducible training runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Training / Evaluation loops
# ---------------------------------------------------------------------------

def train_one_epoch(model, dataloader, criterion, optimizer, lambda_sparsity,
                    epoch, is_prunable=True):
    """
    Runs one full epoch of training with optional sparsity regularization.

    For prunable models, the total loss integrates the task loss (CrossEntropy)
    with the sparsity penalty scaled by lambda_sparsity. The sparsity loss
    function automatically selects L1 or L0 (Hard Concrete) depending on the
    gate type present in the model.

    Returns:
        (avg_loss, top1_acc, top5_acc) for the epoch.
    """
    model.train()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    pbar = tqdm(total=len(dataloader), desc=f"Epoch {epoch:02d}", position=0,
                leave=True, ncols=110)

    for inputs, targets in dataloader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        ce_loss = criterion(outputs, targets)

        if is_prunable and lambda_sparsity > 0:
            sparsity_loss = calculate_sparsity_loss(model)
            total_loss = ce_loss + lambda_sparsity * sparsity_loss
        else:
            total_loss = ce_loss

        total_loss.backward()
        optimizer.step()

        accs = calculate_topk_accuracy(outputs, targets, topk=(1, 5))
        n = inputs.size(0)
        loss_meter.update(total_loss.item(), n)
        top1_meter.update(accs["top1"], n)
        top5_meter.update(accs["top5"], n)

        pbar.update(1)
        pbar.set_postfix({
            "Loss": f"{loss_meter.avg:.4f}",
            "Top-1": f"{top1_meter.avg:.1f}%",
            "Top-5": f"{top5_meter.avg:.1f}%",
        })

    pbar.close()
    return loss_meter.avg, top1_meter.avg, top5_meter.avg


def evaluate(model, dataloader, criterion):
    """
    Evaluates model on a dataloader with no gradient computation.

    Returns:
        (avg_loss, top1_acc, top5_acc).
    """
    model.eval()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            ce_loss = criterion(outputs, targets)

            accs = calculate_topk_accuracy(outputs, targets, topk=(1, 5))
            n = inputs.size(0)
            loss_meter.update(ce_loss.item(), n)
            top1_meter.update(accs["top1"], n)
            top5_meter.update(accs["top5"], n)

    return loss_meter.avg, top1_meter.avg, top5_meter.avg


# ---------------------------------------------------------------------------
# Full training pipeline for one model configuration
# ---------------------------------------------------------------------------

def execute_pipeline(model, trainloader, testloader, criterion, args,
                     config_name, lamba=0.0, is_prunable=True,
                     checkpoint_path=None):
    """
    Runs the complete training pipeline for a single model/lambda configuration.

    Features:
    - Warmup + cosine annealing learning rate schedule
    - Patience-based early stopping with best-model restoration
    - Per-epoch JSON logging (train/val loss, Top-1/Top-5 accuracy, sparsity)
    - Final FLOPs reduction estimate (prunable models only)

    Args:
        model:           PyTorch model to train.
        trainloader:     Training data DataLoader.
        testloader:      Validation data DataLoader.
        criterion:       Loss function (CrossEntropyLoss).
        args:            Parsed CLI arguments namespace.
        config_name:     Human-readable experiment label for logging.
        lamba:           L1/L0 sparsity penalty coefficient.
        is_prunable:     Whether the model has prunable layers.
        checkpoint_path: Where to save the best model (default: auto-named).

    Returns:
        (final_val_top1, final_sparsity, flop_reduction_x)
    """
    print(f"\n{'='*65}")
    print(f"  🚀  {config_name}")
    print(f"  Device: {DEVICE} | λ={lamba} | Gate: {getattr(args, 'gate_type', 'N/A')}")
    print(f"{'='*65}")

    if checkpoint_path is None:
        safe_name = config_name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        checkpoint_path = f"experiments/checkpoints/{safe_name}_best.pth"

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = WarmupCosineScheduler(optimizer, total_epochs=args.epochs,
                                      warmup_epochs=max(1, args.epochs // 10))
    stopper = EarlyStopping(patience=args.patience, mode="max",
                            checkpoint_path=checkpoint_path, verbose=True)
    logger = EpochLogger(log_path="experiments/training_log.json",
                         config_name=config_name)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_top1, train_top5 = train_one_epoch(
            model, trainloader, criterion, optimizer, lamba, epoch, is_prunable)
        val_loss, val_top1, val_top5 = evaluate(model, testloader, criterion)
        scheduler.step()

        spa_pct, red_x = 0.0, 1.0
        flop_x = 1.0
        if is_prunable:
            metrics = get_sparsity_metrics(model)
            spa_pct = metrics["sparsity_percentage"]
            red_x = metrics["effective_reduction_ratio"]
            flop_info = estimate_flops_reduction(model)
            flop_x = flop_info["estimated_flop_reduction_x"]

        # Log epoch data
        logger.log(epoch,
                   train_loss=train_loss, train_top1=train_top1, train_top5=train_top5,
                   val_loss=val_loss, val_top1=val_top1, val_top5=val_top5,
                   sparsity_pct=spa_pct, param_reduction_x=red_x,
                   flop_reduction_x=flop_x, lr=scheduler.get_last_lr()[0])

        # Pretty epoch summary
        spa_str = f"{spa_pct:5.1f}%" if is_prunable else "  N/A "
        flop_str = f"{flop_x:.2f}x" if is_prunable else "1.00x"
        print(f"   [Val] Loss={val_loss:.4f} | Top-1={val_top1:5.1f}% | "
              f"Top-5={val_top5:5.1f}% | Dead={spa_str} | FLOPs↓={flop_str} | "
              f"LR={scheduler.get_last_lr_str()}")

        if stopper(model, val_top1):
            print(f"   ⏹  Early stopping triggered at epoch {epoch}.")
            break

    # Restore best checkpoint before final eval
    stopper.restore_best(model)
    logger.save()

    _, final_top1, _ = evaluate(model, testloader, criterion)
    final_spa, final_flop_x = 0.0, 1.0
    if is_prunable:
        m = get_sparsity_metrics(model)
        final_spa = m["sparsity_percentage"]
        final_flop_x = estimate_flops_reduction(model)["estimated_flop_reduction_x"]
        print(f"\n  ✅  Final → Top-1: {final_top1:.2f}% | "
              f"Sparsity: {final_spa:.2f}% | FLOPs↓: {final_flop_x:.2f}x")
    else:
        print(f"\n  ✅  Final → Top-1: {final_top1:.2f}%")

    return final_top1, final_spa, final_flop_x


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_transforms(arch: str, augment: bool = True):
    """
    Constructs CIFAR-10 data transforms.

    Training uses random crop + horizontal flip (standard augmentation for
    CIFAR-10 that consistently improves generalization by ~2–3%).
    Validation always uses only normalization.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    if augment:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_tf, val_tf


def main():
    parser = argparse.ArgumentParser(
        description="Structurally Sparse Neural Networks — Advanced Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data / training
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Mini-batch size for training and validation.")
    parser.add_argument("--lr", type=float, default=5e-3,
                        help="Peak learning rate (after warmup).")
    parser.add_argument("--epochs", type=int, default=25,
                        help="Maximum training epochs per configuration.")
    parser.add_argument("--patience", type=int, default=7,
                        help="Early stopping patience (epochs without Top-1 improvement).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Global random seed for reproducibility.")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable training data augmentation.")

    # Architecture
    parser.add_argument("--arch", type=str, default="mlp", choices=["mlp", "conv"],
                        help="Network backbone: 'mlp' (feed-forward) or 'conv' (CNN).")
    parser.add_argument("--gate-type", type=str, default="sigmoid",
                        choices=["sigmoid", "ste", "hard_concrete"],
                        help="Pruning gate mechanism: sigmoid | ste | hard_concrete.")
    parser.add_argument("--temperature", type=float, default=5.0,
                        help="Gate temperature (sigmoid/STE sharpness).")

    # Sparsity sweep
    parser.add_argument("--lambdas", type=float, nargs="+",
                        default=[0.001, 0.1, 1.0],
                        help="L1/L0 sparsity penalty values to sweep over.")

    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs("experiments/models", exist_ok=True)
    os.makedirs("experiments/checkpoints", exist_ok=True)

    # ── Dataset ──────────────────────────────────────────────────────────────
    augment = not args.no_augment
    train_tf, val_tf = build_transforms(args.arch, augment=augment)

    print(f"\n📦  Loading CIFAR-10  |  arch={args.arch}  |  gate={args.gate_type}  |"
          f"  augment={augment}")
    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=train_tf)
    testset  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=val_tf)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    testloader  = torch.utils.data.DataLoader(
        testset,  batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    criterion = nn.CrossEntropyLoss()
    results = []

    # ── 1. Dense Baseline ─────────────────────────────────────────────────
    if args.arch == "mlp":
        baseline = BaselineNet().to(DEVICE)
    else:
        baseline = ConvBaselineNet().to(DEVICE)

    base_top1, _, _ = execute_pipeline(
        baseline, trainloader, testloader, criterion, args,
        config_name=f"{args.arch.upper()}BaselineNet (Dense Control)",
        lamba=0.0, is_prunable=False)
    results.append({
        "arch": args.arch, "gate_type": "none", "model": "Baseline",
        "lambda": 0.0, "top1_accuracy": base_top1, "sparsity_pct": 0.0,
        "flop_reduction_x": 1.0,
    })

    # ── 2. Pruned Configurations ──────────────────────────────────────────
    for lamba in args.lambdas:
        if args.arch == "mlp":
            model = SelfPruningNet(gate_type=args.gate_type,
                                   temperature=args.temperature).to(DEVICE)
        else:
            model = ConvPruningNet(gate_type=args.gate_type,
                                   temperature=args.temperature).to(DEVICE)

        label = f"{args.arch.upper()}PruningNet [{args.gate_type}] λ={lamba}"
        top1, spa, flop_x = execute_pipeline(
            model, trainloader, testloader, criterion, args,
            config_name=label, lamba=lamba, is_prunable=True)

        results.append({
            "arch": args.arch, "gate_type": args.gate_type, "model": "SelfPruning",
            "lambda": lamba, "top1_accuracy": top1,
            "sparsity_pct": spa, "flop_reduction_x": flop_x,
        })
        torch.save(model.state_dict(),
                   f"experiments/models/model_{args.arch}_{args.gate_type}_lambda_{lamba}.pth")

        # Layer-wise breakdown
        print(f"\n  📊  Layer-wise sparsity breakdown for λ={lamba}:")
        for rec in layer_wise_sparsity(model):
            print(f"       {rec['layer_name']:30s} [{rec['layer_type']:6s}] "
                  f"dead={rec['sparsity_pct']:5.1f}%  ({rec['pruned_gates']}/{rec['total_gates']})")

    # ── Results table ─────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  📈  Summary Table")
    print(f"{'='*65}")
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv("experiments/results.csv", index=False)
    print(f"\n  ✅  Results saved to experiments/results.csv")
    print(f"  ✅  Training log saved to experiments/training_log.json")


if __name__ == "__main__":
    main()
