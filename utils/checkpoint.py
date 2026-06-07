"""
Checkpoint save/load utilities.

Handles complete training state persistence: model weights, optimizer state,
scheduler state, epoch, best metrics, and scaler state for AMP.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
    is_best: bool = False,
    max_keep: int = 5,
) -> None:
    """
    Save a training checkpoint.

    Args:
        state: Dictionary containing:
            - epoch: Current epoch number.
            - model_state_dict: Model weights.
            - optimizer_state_dict: Optimizer state.
            - scheduler_state_dict: LR scheduler state (optional).
            - scaler_state_dict: GradScaler state for AMP (optional).
            - best_val_loss: Best validation loss so far.
            - config: Training configuration.
        filepath: Path to save the checkpoint.
        is_best: If True, also save as 'best.pth' in the same directory.
        max_keep: Maximum number of epoch checkpoints to keep.
    """
    dirpath = Path(filepath).parent
    dirpath.mkdir(parents=True, exist_ok=True)

    torch.save(state, filepath)

    if is_best:
        best_path = dirpath / "best.pth"
        torch.save(state, str(best_path))

    # Cleanup old checkpoints (keep only max_keep most recent)
    _cleanup_old_checkpoints(str(dirpath), max_keep)


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Load a training checkpoint and restore states.

    Args:
        filepath: Path to the checkpoint file.
        model: Model to load weights into.
        optimizer: Optimizer to restore state (optional).
        scheduler: LR scheduler to restore state (optional).
        scaler: GradScaler to restore state (optional).
        device: Device to map tensors to.

    Returns:
        Dictionary with metadata (epoch, best_val_loss, config).
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    return {
        "epoch": checkpoint.get("epoch", 0),
        "best_val_loss": checkpoint.get("best_val_loss", float("inf")),
        "config": checkpoint.get("config", {}),
    }


def _cleanup_old_checkpoints(directory: str, max_keep: int) -> None:
    """Remove old epoch checkpoints, keeping only the most recent max_keep."""
    dirpath = Path(directory)
    # Find all epoch checkpoint files (pattern: epoch_NNN.pth)
    epoch_files = sorted(
        [f for f in dirpath.glob("epoch_*.pth")],
        key=lambda f: f.stat().st_mtime,
    )

    # Keep best.pth always; only prune epoch_*.pth files
    while len(epoch_files) > max_keep:
        oldest = epoch_files.pop(0)
        oldest.unlink()
