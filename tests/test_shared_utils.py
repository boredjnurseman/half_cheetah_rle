"""Tests for shared reinforcement-learning experiment utilities."""

import csv
from pathlib import Path

import numpy as np
import pytest

from src.agents.sac_agent import SACAgent
from src.utils.checkpoints import (
    load_policy_checkpoint,
    milestone_checkpoint_path,
    save_policy_checkpoint,
    should_replace_best,
)
from src.utils.log_metrics import MetricsWriter
from src.utils.normalised_actions import sample_normalised_action, scale_action
from src.utils.policy_evaluation import evaluate_policy
from src.utils.training_config import load_training_config


def _config_yaml(total_steps: int, milestone_steps: list[int]) -> str:
    """Return a complete configuration fixture with selected schedule values."""
    milestones = ", ".join(str(step) for step in milestone_steps)
    return f"""
env_id: Pendulum-v1
seed: 7
env_kwargs: {{}}
cuda: false
model: {{hidden_dims: [8], activation: relu}}
optimiser: {{actor_lr: 0.0003, critic_lr: 0.0003, alpha_lr: 0.0003}}
sac: {{gamma: 0.99, tau: 0.005, initial_alpha: 0.2}}
training:
  replay_capacity: 128
  replay_sampling: uniform
  batch_size: 8
  warmup_steps: 8
  total_steps: {total_steps}
  update_every: 1
  log_interval: 8
  milestone_steps: [{milestones}]
evaluation: {{interval: 16, episodes: 1}}
artifacts: {{root: outputs/test}}
"""


def test_half_cheetah_config_defines_six_policy_milestones():
    """The full preset must describe the agreed six-policy comparison."""
    config = load_training_config("configs/sac_half_cheetah.yaml")

    assert config.env_id == "HalfCheetah-v5"
    assert config.total_steps == 100_000
    assert config.milestone_steps == (0, 20_000, 40_000, 60_000, 80_000, 100_000)
    assert config.run_dir == Path(
        "outputs/experiments/half-cheetah/sac_uniform_relu_500336"
    )
    assert config.best_checkpoint_path == (config.run_dir / "checkpoints" / "best.pt")


@pytest.mark.parametrize(
    "milestones",
    [[20, 40], [0, 40, 20], [0, 20, 20], [0, 120]],
)
def test_config_rejects_invalid_milestone_schedule(tmp_path, milestones):
    """Milestones must begin at zero and increase uniquely within the run."""
    path = tmp_path / "invalid.yaml"
    path.write_text(_config_yaml(total_steps=100, milestone_steps=milestones))

    with pytest.raises(ValueError, match="milestone_steps"):
        load_training_config(path)


def test_milestone_checkpoint_path_zero_pads_the_step(tmp_path):
    """Lexical filenames must also describe chronological milestone order."""
    assert milestone_checkpoint_path(tmp_path, 20_000) == (tmp_path / "step-020000.pt")


def test_scale_action_maps_normalised_endpoints_to_environment_bounds():
    """The canonical policy range must span arbitrary environment bounds."""
    low = np.array([-2.0, -1.0], dtype=np.float32)
    high = np.array([2.0, 3.0], dtype=np.float32)

    assert np.array_equal(scale_action(np.array([-1.0, -1.0]), low, high), low)
    assert np.array_equal(scale_action(np.array([1.0, 1.0]), low, high), high)


def test_sample_normalised_action_respects_shape_and_bounds():
    """Warm-up actions must share the actor's shape and canonical bounds."""
    action = sample_normalised_action(3, np.random.default_rng(7))

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert np.all((-1.0 <= action) & (action <= 1.0))


def test_policy_checkpoint_round_trip_preserves_deterministic_action(tmp_path):
    """A saved actor must reproduce deterministic inference and metadata."""
    config = load_training_config("configs/sac_smoke_test.yaml")
    agent = SACAgent(3, 1, [8], activation="relu")
    observation = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    expected = agent.select_action(observation, deterministic=True)
    path = tmp_path / "step-000000.pt"

    save_policy_checkpoint(path, agent, config, [-2.0], [2.0], 0, -500.0)
    loaded = load_policy_checkpoint(path)

    assert np.allclose(loaded.select_action(observation), expected)
    assert loaded.step == 0
    assert loaded.mean_return == -500.0


def test_evaluation_uses_distinct_episode_seeds_and_aggregates_returns():
    """Evaluation must aggregate every complete deterministically seeded episode."""
    seen: list[int] = []

    def rollout(seed: int) -> float:
        """Record and return the supplied episode seed."""
        seen.append(seed)
        return float(seed)

    result = evaluate_policy(rollout, episodes=3, seed=10)

    assert seen == [10, 11, 12]
    assert result.returns == (10.0, 11.0, 12.0)
    assert result.mean_return == 11.0


def test_best_checkpoint_replaces_only_on_strict_improvement():
    """Equal returns must not rewrite the selected best-policy checkpoint."""
    assert should_replace_best(-249.0, -250.0)
    assert not should_replace_best(-250.0, -250.0)
    assert not should_replace_best(-251.0, -250.0)


def test_metrics_writer_emits_csv_and_tensorboard_outputs(tmp_path):
    """Every scalar must be available in portable and live formats."""
    csv_path = tmp_path / "metrics.csv"
    tensorboard_dir = tmp_path / "tensorboard"

    with MetricsWriter(csv_path, tensorboard_dir) as writer:
        writer.log("evaluation", 0, {"mean_return": -500.0})

    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows == [
        {
            "step": "0",
            "category": "evaluation",
            "metric": "mean_return",
            "value": "-500.0",
        }
    ]
    assert any(tensorboard_dir.glob("events.out.tfevents.*"))
