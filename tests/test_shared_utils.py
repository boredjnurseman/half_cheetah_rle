"""Tests for shared reinforcement-learning utilities."""

from pathlib import Path

import numpy as np
import pytest

from src.utils.actions import sample_normalised_action, scale_action
from src.utils.config import load_training_config


def test_scale_action_maps_normalised_endpoints_to_pendulum_bounds():
    """The policy's canonical range must span Pendulum's full action range."""
    low = np.array([-2.0], dtype=np.float32)
    high = np.array([2.0], dtype=np.float32)

    assert np.array_equal(scale_action(np.array([-1.0]), low, high), low)
    assert np.array_equal(scale_action(np.array([0.0]), low, high), np.array([0.0]))
    assert np.array_equal(scale_action(np.array([1.0]), low, high), high)


def test_sample_normalised_action_respects_shape_and_bounds():
    """Warm-up actions must share the actor's shape and canonical bounds."""
    action = sample_normalised_action(3, np.random.default_rng(7))

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert np.all((-1.0 <= action) & (action <= 1.0))


def test_smoke_config_loads_complete_pendulum_contract():
    """The smoke preset must remain short while exercising every subsystem."""
    config = load_training_config(Path("configs/smoke_test.yaml"))

    assert config.env_id == "Pendulum-v1"
    assert config.total_steps == 64
    assert config.warmup_steps == 8
    assert config.batch_size == 8
    assert config.evaluation_episodes == 1
    assert config.checkpoint_path.name == "best.pt"


def test_config_rejects_batch_larger_than_replay_capacity(tmp_path):
    """Sampling must never request more storage than the buffer can hold."""
    path = tmp_path / "invalid.yaml"
    path.write_text(
        """
env_id: Pendulum-v1
seed: 7
env_kwargs: {}
cuda: false
model: {hidden_dims: [8], activation: relu}
optimiser: {actor_lr: 0.0003, critic_lr: 0.0003, alpha_lr: 0.0003}
sac: {gamma: 0.99, tau: 0.005, initial_alpha: 0.2}
training: {replay_capacity: 4, batch_size: 8, warmup_steps: 8, total_steps: 16, update_every: 1, log_interval: 1, evaluation_interval: 8, evaluation_episodes: 1}
artifacts: {checkpoint_path: outputs/checkpoints/test/best.pt, csv_path: outputs/metrics/test/training.csv, tensorboard_dir: outputs/tensorboard/test}
"""
    )

    with pytest.raises(ValueError, match="batch_size"):
        load_training_config(path)
