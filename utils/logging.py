"""
Logging utilities for training.

Supports TensorBoard logging for scalars, images, and histograms,
plus CSV logging as a fallback / lightweight alternative.
"""

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch


class TrainingLogger:
    """
    Unified logger for training metrics, images, and model diagnostics.

    Logs to TensorBoard and/or CSV file.

    Args:
        log_dir: Directory for log outputs.
        experiment_name: Name of the experiment (subdirectory).
        use_tensorboard: Enable TensorBoard logging.
    """

    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        use_tensorboard: bool = True,
    ):
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.use_tensorboard = use_tensorboard
        self._tb_writer = None
        self._csv_path = self.log_dir / "metrics.csv"
        self._csv_writer = None
        self._csv_file = None
        self._csv_fields: Optional[List[str]] = None

        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self._tb_writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a single scalar value."""
        if self._tb_writer is not None:
            self._tb_writer.add_scalar(tag, value, step)

    def log_scalars(self, scalars: Dict[str, float], step: int) -> None:
        """Log multiple scalar values at once."""
        for tag, value in scalars.items():
            self.log_scalar(tag, value, step)

    def log_image_grid(
        self,
        tag: str,
        images: torch.Tensor,
        step: int,
        nrow: int = 4,
    ) -> None:
        """
        Log a grid of images to TensorBoard.

        Args:
            tag: Image tag name.
            images: (N, C, H, W) tensor in [-1, 1].
            step: Global step.
            nrow: Number of images per row in grid.
        """
        if self._tb_writer is not None:
            from torchvision.utils import make_grid
            # Convert [-1, 1] -> [0, 1] for TensorBoard
            grid = make_grid(
                images.clamp(-1, 1) * 0.5 + 0.5,
                nrow=nrow,
                padding=2,
                normalize=False,
            )
            self._tb_writer.add_image(tag, grid, step)

    def log_metrics_csv(self, metrics: Dict[str, float], epoch: int) -> None:
        """
        Append a row of metrics to CSV file.

        Args:
            metrics: Dictionary of metric_name -> value.
            epoch: Current epoch.
        """
        row = {"epoch": epoch, **metrics}

        if self._csv_writer is None:
            self._csv_fields = list(row.keys())
            self._csv_file = open(self._csv_path, "w", newline="")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_fields)
            self._csv_writer.writeheader()

        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def log_model_graph(self, model: torch.nn.Module, input_example: tuple) -> None:
        """Log model graph to TensorBoard."""
        if self._tb_writer is not None:
            try:
                self._tb_writer.add_graph(model, input_example)
            except Exception:
                pass  # Graph logging can fail for complex models

    def close(self) -> None:
        """Close all log writers."""
        if self._tb_writer is not None:
            self._tb_writer.close()
        if self._csv_file is not None:
            self._csv_file.close()

    def __del__(self):
        self.close()
