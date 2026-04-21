import torch
import torch.nn as nn
from typing import Optional


class EarlyStopping:
    """
    Patience-based early stopping with best-model checkpointing.

    Monitors a validation metric (default: loss, minimized) after each epoch.
    When the metric fails to improve for ``patience`` consecutive epochs,
    training is halted and the best checkpoint is automatically restored.

    This prevents overfitting and removes the need to hand-tune epoch counts
    when sweeping over sparsity penalties.

    Args:
        patience (int): Epochs to wait after last improvement before stopping.
        min_delta (float): Minimum improvement threshold to count as progress.
        mode (str): ``"min"`` for loss, ``"max"`` for accuracy.
        checkpoint_path (str): Where to save the best model state dict.
        verbose (bool): Print messages on improvement and trigger.

    Example::

        stopper = EarlyStopping(patience=5, mode="max", checkpoint_path="best.pth")
        for epoch in range(max_epochs):
            train(...)
            val_acc = evaluate(...)
            if stopper(model, val_acc):
                break
        stopper.restore_best(model)
    """

    def __init__(self, patience: int = 7, min_delta: float = 1e-4,
                 mode: str = "min", checkpoint_path: str = "best_model.pth",
                 verbose: bool = True) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got '{mode}'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.checkpoint_path = checkpoint_path
        self.verbose = verbose

        self.best_score: Optional[float] = None
        self.counter: int = 0
        self.triggered: bool = False

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < self.best_score - self.min_delta
        else:
            return score > self.best_score + self.min_delta

    def __call__(self, model: nn.Module, score: float) -> bool:
        """
        Evaluate the metric and decide whether to stop.

        Args:
            model: The current model (saved if score improved).
            score: The current epoch's metric value.

        Returns:
            bool: ``True`` if training should stop, ``False`` otherwise.
        """
        if self._is_improvement(score):
            self.best_score = score
            self.counter = 0
            torch.save(model.state_dict(), self.checkpoint_path)
            if self.verbose:
                direction = "↓" if self.mode == "min" else "↑"
                print(f"   [EarlyStopping] {direction} Improved to {score:.4f} — checkpoint saved.")
        else:
            self.counter += 1
            if self.verbose:
                print(f"   [EarlyStopping] No improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.triggered = True
                if self.verbose:
                    print(f"   [EarlyStopping] Triggered — restoring best checkpoint.")
                return True
        return False

    def restore_best(self, model: nn.Module) -> None:
        """Load the best saved state dict back into ``model``."""
        import os
        if os.path.exists(self.checkpoint_path):
            model.load_state_dict(torch.load(self.checkpoint_path, map_location="cpu", weights_only=True))
            if self.verbose:
                print(f"   [EarlyStopping] Best checkpoint restored from '{self.checkpoint_path}'")
        else:
            if self.verbose:
                print(f"   [EarlyStopping] No checkpoint found at '{self.checkpoint_path}'.")
