"""Tests for shared reinforcement-learning utilities."""

import csv
from pathlib import Path

import numpy as np
import pytest

from src.agents.sac_agent import SACAgent
from src.utils.actions import sample_normalised_action, scale_action
from src.utils.checkpoints import (
    load_policy_checkpoint,
    save_policy_checkpoint,
    should_replace_best,
)
from src.utils.config import load_training_config
from src.utils.evaluation import evaluate_policy
from src.utils.metrics import MetricsWriter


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


def test_policy_checkpoint_round_trip_preserves_deterministic_action(tmp_path):
    """An evaluation checkpoint must reproduce the selected actor exactly."""
    config = load_training_config("configs/smoke_test.yaml")
    agent = SACAgent(3, 1, [8], activation="relu")
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    expected = agent.select_action(obs, deterministic=True)
    path = tmp_path / "best.pt"

    save_policy_checkpoint(
        path,
        agent,
        config,
        np.array([-2.0]),
        np.array([2.0]),
        step=32,
        mean_return=-400.0,
    )
    loaded = load_policy_checkpoint(path)

    assert np.allclose(loaded.select_action(obs), expected)
    assert loaded.env_id == "Pendulum-v1"
    assert loaded.step == 32
    assert loaded.mean_return == -400.0


def test_evaluation_aggregates_complete_episode_returns():
    """Evaluation statistics must cover every requested complete episode."""
    returns = iter([-100.0, -200.0, -300.0])

    def rollout(_episode_seed: int) -> float:
        """Return the next deterministic fixture result."""
        return next(returns)

    result = evaluate_policy(rollout, episodes=3, seed=10)

    assert result.returns == (-100.0, -200.0, -300.0)
    assert result.mean_return == -200.0
    assert np.isclose(result.std_return, np.std([-100.0, -200.0, -300.0]))


def test_best_checkpoint_replaces_only_on_strict_improvement():
    """Equal evaluation returns must not rewrite the selected checkpoint."""
    assert should_replace_best(-249.0, -250.0)
    assert not should_replace_best(-250.0, -250.0)
    assert not should_replace_best(-251.0, -250.0)


def test_metrics_writer_emits_csv_rows_and_tensorboard_event(tmp_path):
    """Each scalar must be available in portable and live-monitoring formats."""
    csv_path = tmp_path / "metrics" / "training.csv"
    tensorboard_dir = tmp_path / "tensorboard"

    with MetricsWriter(csv_path, tensorboard_dir) as writer:
        writer.log("update", 8, {"critic_loss": 1.25, "alpha": 0.2})

    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows == [
        {
            "step": "8",
            "category": "update",
            "metric": "critic_loss",
            "value": "1.25",
        },
        {"step": "8", "category": "update", "metric": "alpha", "value": "0.2"},
    ]
    assert any(tensorboard_dir.glob("events.out.tfevents.*"))
