import json
import os
import time
import torch
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Running Average Meter
# ---------------------------------------------------------------------------

class AverageMeter:
    """
    Computes and stores running average and current value of a scalar metric.

    Typical usage: tracking loss, accuracy, or sparsity over mini-batches
    within a single epoch without accumulating all values in memory.

    Example::

        meter = AverageMeter()
        for batch in loader:
            value = compute_metric(batch)
            meter.update(value, n=len(batch))
        print(meter.avg)
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val: float = 0.0
        self.avg: float = 0.0
        self.sum: float = 0.0
        self.count: int = 0

    def update(self, val: float, n: int = 1) -> None:
        """
        Updates the running average with a new observation.

        Args:
            val: The new metric value (e.g., batch loss or accuracy).
            n:   Weight of this observation (typically the batch size).
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ---------------------------------------------------------------------------
# Top-K Accuracy
# ---------------------------------------------------------------------------

def calculate_accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Computes top-1 classification accuracy.

    Args:
        outputs: Model logits of shape (N, C).
        targets: Ground truth integer labels of shape (N,).

    Returns:
        Top-1 accuracy as a percentage (0.0–100.0).
    """
    _, predicted = outputs.max(1)
    total = targets.size(0)
    correct = predicted.eq(targets).sum().item()
    return (correct / total) * 100.0


def calculate_topk_accuracy(outputs: torch.Tensor, targets: torch.Tensor,
                             topk: tuple = (1, 5)) -> Dict[str, float]:
    """
    Computes Top-K classification accuracy for multiple K values simultaneously.

    Top-K accuracy counts a prediction as correct if the ground-truth label
    appears in the model's K highest-confidence predictions.  Top-5 is a
    standard secondary metric on CIFAR-10 results alongside Top-1.

    Args:
        outputs: Model logits of shape (N, C).
        targets: Ground truth integer labels of shape (N,).
        topk:    Tuple of K values to evaluate (default: Top-1 and Top-5).

    Returns:
        dict mapping ``"top{k}"`` → accuracy percentage for each k in topk.

    Example::

        accs = calculate_topk_accuracy(logits, labels, topk=(1, 5))
        print(accs["top1"], accs["top5"])
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)

        # Get top-maxk predictions
        _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)  # (N, maxk)
        pred = pred.t()                                                   # (maxk, N)
        correct = pred.eq(targets.view(1, -1).expand_as(pred))           # (maxk, N)

        results: Dict[str, float] = {}
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            results[f"top{k}"] = (correct_k / batch_size * 100.0).item()

    return results


# ---------------------------------------------------------------------------
# Epoch Logger
# ---------------------------------------------------------------------------

class EpochLogger:
    """
    Structured per-epoch metric logger with JSON serialization.

    Records training and validation metrics for every epoch into an in-memory
    log that can be flushed to disk at any point.  The resulting JSON file
    enables rich offline analysis and visualization of training dynamics.

    Args:
        log_path (str): File path for the JSON output log.
        config_name (str): Human-readable label for this training run
            (written into each record for multi-run comparison).

    Example::

        logger = EpochLogger("experiments/run_log.json", "SelfPruningNet λ=0.1")
        for epoch in range(epochs):
            train_loss, train_acc = train(...)
            val_loss, val_acc = evaluate(...)
            logger.log(epoch, train_loss=train_loss, train_acc=train_acc,
                       val_loss=val_loss, val_acc=val_acc, sparsity=20.5)
        logger.save()
    """

    def __init__(self, log_path: str, config_name: str = "run") -> None:
        self.log_path = log_path
        self.config_name = config_name
        self.records: List[Dict] = []
        self._start_time = time.time()

    def log(self, epoch: int, **metrics) -> None:
        """
        Appends an epoch record.

        Args:
            epoch:    Current epoch index (1-indexed).
            **metrics: Any keyword float metrics (train_loss, val_acc, sparsity, etc.)
        """
        record = {
            "config": self.config_name,
            "epoch": epoch,
            "elapsed_sec": round(time.time() - self._start_time, 2),
            **{k: round(float(v), 6) for k, v in metrics.items()},
        }
        self.records.append(record)

    def save(self) -> None:
        """Persists the log to disk as a JSON array."""
        os.makedirs(os.path.dirname(self.log_path) if os.path.dirname(self.log_path) else ".", exist_ok=True)
        # Load existing log if present (for appending across runs)
        existing: List[Dict] = []
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, "r") as f:
                    existing = json.load(f)
            except (json.JSONDecodeError, IOError):
                existing = []

        combined = existing + self.records
        with open(self.log_path, "w") as f:
            json.dump(combined, f, indent=2)

    def summary(self) -> Optional[Dict]:
        """Returns the last logged record (epoch summary), or None if empty."""
        return self.records[-1] if self.records else None
