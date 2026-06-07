"""
Learning rate scheduler configurations.

Supports:
    - Cosine annealing with linear warmup
    - Step decay
    - Reduce on plateau

All schedulers support linear warmup as a separate phase.
"""

import math
from typing import Optional

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, StepLR, ReduceLROnPlateau


def create_scheduler(
    optimizer: Optimizer,
    scheduler_type: str = "cosine",
    epochs: int = 100,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6,
    **kwargs,
):
    """
    Create a learning rate scheduler with optional warmup.

    Args:
        optimizer: The optimizer to schedule.
        scheduler_type: Type of scheduler: "cosine", "step", "plateau".
        epochs: Total number of training epochs.
        warmup_epochs: Number of linear warmup epochs.
        min_lr: Minimum learning rate (for cosine).
        **kwargs: Additional scheduler-specific arguments.

    Returns:
        LR scheduler instance.
    """
    base_lr = optimizer.param_groups[0]["lr"]

    if scheduler_type == "cosine":
        return _cosine_warmup_scheduler(
            optimizer, epochs, warmup_epochs, min_lr, base_lr
        )
    elif scheduler_type == "step":
        step_size = kwargs.get("step_size", 30)
        gamma = kwargs.get("gamma", 0.1)
        # Simple step decay (warmup handled separately)
        return StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_type == "plateau":
        patience = kwargs.get("patience", 10)
        factor = kwargs.get("factor", 0.5)
        return ReduceLROnPlateau(
            optimizer, mode="min", patience=patience, factor=factor,
            min_lr=min_lr,
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


def _cosine_warmup_scheduler(
    optimizer: Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr: float,
    base_lr: float,
) -> LambdaLR:
    """
    Cosine annealing with linear warmup.

    Warmup: linearly increase LR from 0 to base_lr over warmup_epochs.
    Cosine: decay from base_lr to min_lr over remaining epochs.
    """

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            # Linear warmup: 0 → 1
            return (epoch + 1) / warmup_epochs
        else:
            # Cosine annealing: base_lr → min_lr
            progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            # Scale so minimum is min_lr/base_lr
            min_factor = min_lr / base_lr
            return min_factor + (1.0 - min_factor) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)
