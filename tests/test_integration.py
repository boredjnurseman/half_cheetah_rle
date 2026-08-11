"""Integration tests for training and evaluation workflows."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.train import train
from src.utils.config import load_training_config


def test_train_script_help_runs_from_repository_root():
    """The documented direct script entry point must resolve project imports."""
    result = subprocess.run(
        [sys.executable, "scripts/train.py", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout


def test_tiny_pendulum_training_writes_checkpoint_and_finite_metrics(tmp_path):
    """The smoke preset must exercise collection, updates, evaluation, and outputs."""
    base = load_training_config("configs/smoke_test.yaml")
    config = replace(
        base,
        checkpoint_path=tmp_path / "checkpoints" / "best.pt",
        csv_path=tmp_path / "metrics" / "training.csv",
        tensorboard_dir=tmp_path / "tensorboard",
    )

    result = train(config)

    assert result.checkpoint_path.exists()
    assert result.best_step in (32, 64)
    assert np.isfinite(result.best_mean_return)
    assert config.csv_path.exists()
    assert any(config.tensorboard_dir.glob("events.out.tfevents.*"))
