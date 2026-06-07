"""
Main training loop for multi-style image translation.

Features:
    - Mixed-precision training (AMP) for RTX 3050 efficiency
    - Gradient accumulation for effective batch size scaling
    - Gradient clipping for training stability
    - Periodic validation with PSNR/SSIM metrics
    - TensorBoard logging with image visualization
    - Checkpointing with best-model tracking
    - Cosine LR scheduling with warmup
    - Reproducible training with seed control
"""

import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.network import StyleTransferNet
from losses.combined import CombinedLoss
from training.scheduler import create_scheduler
from utils.logging import TrainingLogger
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.io import tensor_to_numpy


class Trainer:
    """
    Full-featured training loop for StyleTransferNet.

    Args:
        model: StyleTransferNet model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        config: Full configuration dictionary.
        device: torch device.
    """

    def __init__(
        self,
        model: StyleTransferNet,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: torch.device = None,
    ):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Model
        self.model = model.to(self.device)

        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Training config
        train_cfg = config["training"]
        self.epochs = train_cfg["epochs"]
        self.grad_clip = train_cfg.get("grad_clip", 1.0)
        self.accumulation_steps = train_cfg.get("accumulation_steps", 1)
        self.use_amp = train_cfg.get("amp", True) and self.device.type == "cuda"
        self.device_type = self.device.type  # "cuda" or "cpu"

        # Loss
        self.criterion = CombinedLoss.from_config(config).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg.get("weight_decay", 1e-5),
            betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
        )

        # Scheduler
        self.scheduler = create_scheduler(
            self.optimizer,
            scheduler_type=train_cfg.get("scheduler", "cosine"),
            epochs=self.epochs,
            warmup_epochs=train_cfg.get("warmup_epochs", 5),
            min_lr=train_cfg.get("min_lr", 1e-6),
        )

        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler(self.device_type, enabled=self.use_amp)

        # Logging
        log_cfg = config.get("logging", {})
        exp_name = config.get("experiment", {}).get("name", "experiment")
        output_dir = config.get("experiment", {}).get("output_dir", "./experiments")
        self.logger = TrainingLogger(
            log_dir=output_dir,
            experiment_name=exp_name,
            use_tensorboard=log_cfg.get("tensorboard", True),
        )
        self.log_every = log_cfg.get("log_every", 50)
        self.vis_every = log_cfg.get("visualize_every", 2)
        self.num_vis_samples = log_cfg.get("num_vis_samples", 8)

        # Checkpointing
        ckpt_cfg = config.get("checkpoint", {})
        self.save_every = ckpt_cfg.get("save_every", 5)
        self.save_best = ckpt_cfg.get("save_best", True)
        self.max_keep = ckpt_cfg.get("max_keep", 5)
        self.ckpt_dir = Path(output_dir) / exp_name / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # State
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.global_step = 0

        # Resume from checkpoint if specified
        resume_path = ckpt_cfg.get("resume", None)
        if resume_path and os.path.isfile(resume_path):
            self._resume_from_checkpoint(resume_path)

    def _resume_from_checkpoint(self, path: str) -> None:
        """Resume training from a checkpoint."""
        print(f"Resuming from checkpoint: {path}")
        meta = load_checkpoint(
            path, self.model, self.optimizer, self.scheduler, self.scaler,
            device=str(self.device),
        )
        self.start_epoch = meta["epoch"] + 1
        self.best_val_loss = meta["best_val_loss"]
        print(f"  Resumed at epoch {self.start_epoch}, best_val_loss={self.best_val_loss:.4f}")

    def train(self) -> None:
        """Run the full training loop."""
        print(f"\n{'='*60}")
        print(f"Training Configuration")
        print(f"{'='*60}")
        print(f"  Device: {self.device}")
        print(f"  Model params: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  Epochs: {self.start_epoch} → {self.epochs}")
        print(f"  Batch size: {self.config['data']['batch_size']}")
        print(f"  Accumulation steps: {self.accumulation_steps}")
        print(f"  Effective batch: {self.config['data']['batch_size'] * self.accumulation_steps}")
        print(f"  AMP: {self.use_amp}")
        print(f"  Train samples: {len(self.train_loader.dataset)}")
        print(f"  Val samples: {len(self.val_loader.dataset)}")
        print(f"{'='*60}\n")

        for epoch in range(self.start_epoch, self.epochs):
            # Train one epoch
            train_metrics = self._train_epoch(epoch)

            # Validation
            val_cfg = self.config.get("validation", {})
            eval_every = val_cfg.get("eval_every", 1)
            if (epoch + 1) % eval_every == 0:
                val_metrics = self._validate_epoch(epoch)
                val_loss = val_metrics["val/total"]
            else:
                val_metrics = {}
                val_loss = float("inf")

            # LR scheduling
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()

            # Log epoch metrics
            current_lr = self.optimizer.param_groups[0]["lr"]
            all_metrics = {**train_metrics, **val_metrics, "lr": current_lr}
            self.logger.log_metrics_csv(all_metrics, epoch)

            # Checkpointing
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            if (epoch + 1) % self.save_every == 0 or is_best:
                self._save_checkpoint(epoch, is_best)

            # Visualization
            if (epoch + 1) % self.vis_every == 0:
                self._visualize_samples(epoch)

            # Epoch summary
            print(
                f"Epoch {epoch+1}/{self.epochs} | "
                f"Train Loss: {train_metrics.get('train/total', 0):.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Best: {self.best_val_loss:.4f}"
            )

        self.logger.close()
        print(f"\nTraining complete! Best val loss: {self.best_val_loss:.4f}")

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_losses = {"total": 0, "l1": 0, "ssim": 0, "edge": 0}
        num_batches = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.epochs} [Train]",
            leave=False,
        )

        self.optimizer.zero_grad()

        for batch_idx, (inputs, targets, style_ids) in enumerate(pbar):
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            style_ids = style_ids.to(self.device, non_blocking=True)

            # Forward pass with AMP
            with torch.amp.autocast(self.device_type, enabled=self.use_amp):
                outputs = self.model(inputs, style_ids)
                loss_dict = self.criterion(outputs, targets, style_ids)
                loss = loss_dict["total"] / self.accumulation_steps

            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()

            # Gradient accumulation step
            if (batch_idx + 1) % self.accumulation_steps == 0:
                # Gradient clipping
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.global_step += 1

                # Logging
                if self.global_step % self.log_every == 0:
                    self.logger.log_scalars({
                        "train_step/total": loss_dict["total"].item(),
                        "train_step/l1": loss_dict["l1"].item(),
                        "train_step/ssim": loss_dict["ssim"].item(),
                        "train_step/edge": loss_dict["edge"].item(),
                    }, self.global_step)

            # Accumulate epoch losses
            epoch_losses["total"] += loss_dict["total"].item()
            epoch_losses["l1"] += loss_dict["l1"].item()
            epoch_losses["ssim"] += loss_dict["ssim"].item()
            epoch_losses["edge"] += loss_dict["edge"].item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss_dict['total'].item():.4f}",
                "l1": f"{loss_dict['l1'].item():.4f}",
            })

        # Average epoch losses
        metrics = {
            f"train/{k}": v / max(1, num_batches)
            for k, v in epoch_losses.items()
        }

        # Log epoch metrics
        for tag, value in metrics.items():
            self.logger.log_scalar(tag, value, epoch)

        return metrics

    @torch.no_grad()
    def _validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        epoch_losses = {"total": 0, "l1": 0, "ssim": 0, "edge": 0}
        num_batches = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch+1}/{self.epochs} [Val]",
            leave=False,
        )

        for inputs, targets, style_ids in pbar:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            style_ids = style_ids.to(self.device, non_blocking=True)

            with torch.amp.autocast(self.device_type, enabled=self.use_amp):
                outputs = self.model(inputs, style_ids)
                loss_dict = self.criterion(outputs, targets, style_ids)

            epoch_losses["total"] += loss_dict["total"].item()
            epoch_losses["l1"] += loss_dict["l1"].item()
            epoch_losses["ssim"] += loss_dict["ssim"].item()
            epoch_losses["edge"] += loss_dict["edge"].item()
            num_batches += 1

        metrics = {
            f"val/{k}": v / max(1, num_batches)
            for k, v in epoch_losses.items()
        }

        for tag, value in metrics.items():
            self.logger.log_scalar(tag, value, epoch)

        return metrics

    @torch.no_grad()
    def _visualize_samples(self, epoch: int) -> None:
        """Generate and log visual samples."""
        self.model.eval()

        # Get a batch from validation
        try:
            inputs, targets, style_ids = next(iter(self.val_loader))
        except StopIteration:
            return

        n = min(self.num_vis_samples, inputs.shape[0])
        inputs = inputs[:n].to(self.device)
        targets = targets[:n].to(self.device)
        style_ids = style_ids[:n].to(self.device)

        with torch.amp.autocast(self.device_type, enabled=self.use_amp):
            outputs = self.model(inputs, style_ids)

        # Log image grids: input | target | output
        vis_images = torch.cat([
            inputs.cpu(),
            targets.cpu(),
            outputs.cpu(),
        ], dim=0)

        self.logger.log_image_grid(
            "samples/input_target_output",
            vis_images,
            epoch,
            nrow=n,
        )

    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        """Save a training checkpoint."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "global_step": self.global_step,
            "config": self.config,
        }

        filepath = str(self.ckpt_dir / f"epoch_{epoch+1:04d}.pth")
        save_checkpoint(state, filepath, is_best=is_best, max_keep=self.max_keep)

        if is_best:
            print(f"  ★ New best model saved (val_loss={self.best_val_loss:.4f})")
