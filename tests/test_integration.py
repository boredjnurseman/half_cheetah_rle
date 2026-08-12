"""Integration tests for training and evaluation workflows."""

import subprocess
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from scripts.evaluate import evaluate_checkpoint
from scripts.train import train
from scripts.visualise import collect_rollout_frames
from src.utils.config import load_training_config


class _ActionSpace:
    """Minimal continuous action-space double used by the render test."""

    low = np.array([-2.0], dtype=np.float32)
    high = np.array([2.0], dtype=np.float32)


class TwoStepRenderEnv:
    """Small environment double that truncates after exactly two steps."""

    action_space = _ActionSpace()

    def reset(self, seed=None):
        """Reset the step counter and return a fixed observation."""
        self.steps = 0
        return np.zeros(3, dtype=np.float32), {}

    def render(self):
        """Return a frame whose values identify the current step."""
        return np.full((2, 3, 3), self.steps, dtype=np.uint8)

    def step(self, action):
        """Advance one step and truncate after the second transition."""
        self.steps += 1
        return np.zeros(3, dtype=np.float32), 1.0, False, self.steps == 2, {}


def test_pendulum_rgb_rendering_dependency_is_available():
    """The installed MVP dependencies must include Pendulum's renderer."""
    assert find_spec("pygame") is not None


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


def test_smoke_checkpoint_evaluates_for_one_complete_episode(tmp_path):
    """A saved smoke policy must support standalone deterministic evaluation."""
    base = load_training_config("configs/smoke_test.yaml")
    config = replace(
        base,
        checkpoint_path=tmp_path / "best.pt",
        csv_path=tmp_path / "training.csv",
        tensorboard_dir=tmp_path / "tensorboard",
    )
    train(config)

    result = evaluate_checkpoint(config.checkpoint_path, episodes=1, seed=11)

    assert len(result.returns) == 1
    assert np.isfinite(result.mean_return)


def test_collect_rollout_frames_stops_at_truncation_and_sums_reward():
    """Frame collection must include the initial and both transition frames."""
    frames, episode_return = collect_rollout_frames(
        TwoStepRenderEnv(),
        lambda _obs: np.array([0.0], dtype=np.float32),
        seed=4,
    )

    assert len(frames) == 3
    assert episode_return == 2.0
