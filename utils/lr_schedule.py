import math
import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineScheduler(_LRScheduler):
    """
    Linear warmup followed by cosine annealing learning rate schedule.

    This two-phase scheduler is the standard choice in modern deep learning
    (BERT, ViT, ResNets trained with modern recipes). During warmup the LR
    ramps linearly from near-zero to ``base_lr``, preventing early training
    instability. After warmup, cosine annealing provides a smooth decay that
    outperforms step-decay in most image classification experiments.

    Schedule::

        epoch < warmup_epochs:  lr = base_lr * epoch / warmup_epochs
        epoch >= warmup_epochs: lr = eta_min + 0.5 * (base_lr - eta_min) *
                                     (1 + cos(π * (epoch - warmup_epochs) /
                                                  (total_epochs - warmup_epochs)))

    Args:
        optimizer: The wrapped optimizer.
        total_epochs (int): Total number of training epochs.
        warmup_epochs (int): Number of linear warmup epochs (default: 5% of total).
        eta_min (float): Minimum LR at the end of cosine decay.
        last_epoch (int): Index of the last epoch (for resuming).

    Example::

        scheduler = WarmupCosineScheduler(optimizer, total_epochs=50, warmup_epochs=5)
        for epoch in range(50):
            train(...)
            scheduler.step()
    """

    def __init__(self, optimizer, total_epochs: int, warmup_epochs: int = None,
                 eta_min: float = 1e-6, last_epoch: int = -1) -> None:
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs if warmup_epochs is not None else max(1, total_epochs // 20)
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        epoch = self.last_epoch
        lrs = []
        for base_lr in self.base_lrs:
            if epoch < self.warmup_epochs:
                # Linear ramp from 0 to base_lr
                lr = base_lr * max(epoch, 1) / self.warmup_epochs
            else:
                # Cosine decay from base_lr to eta_min
                progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
                lr = self.eta_min + 0.5 * (base_lr - self.eta_min) * (1.0 + math.cos(math.pi * progress))
            lrs.append(max(lr, self.eta_min))
        return lrs

    def get_last_lr_str(self) -> str:
        """Human-readable string of the current learning rates."""
        return ", ".join(f"{lr:.2e}" for lr in self.get_last_lr())
