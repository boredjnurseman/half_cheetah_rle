"""Integration tests for training and evaluation workflows."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.eval_checkpoint import evaluate_checkpoint
from scripts.sac_train import evaluation_due, train
from scripts.visualise_checkpoint import (
    collect_rollout_frames,
    discover_milestone_checkpoints,
    video_output_path,
)
from src.utils.checkpoints import load_policy_checkpoint
from src.utils.training_config import load_training_config


class _ActionSpace:
    """Minimal continuous action-space double used by frame collection."""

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
        """Return a frame whose value identifies the current step."""
        return np.full((2, 3, 3), self.steps, dtype=np.uint8)

    def step(self, action):
        """Advance one step and truncate after the second transition."""
        self.steps += 1
        return np.zeros(3, dtype=np.float32), 1.0, False, self.steps == 2, {}


def _temporary_smoke_config(tmp_path):
    """Redirect every smoke artifact into one isolated test directory."""
    return replace(
        load_training_config("configs/sac_smoke_test.yaml"),
        artifact_root=tmp_path,
    )


def test_evaluation_due_combines_interval_milestone_and_final_steps():
    """One predicate must avoid duplicate evaluation at overlapping schedules."""
    config = load_training_config("configs/sac_smoke_test.yaml")

    assert evaluation_due(0, config)
    assert evaluation_due(16, config)
    assert evaluation_due(32, config)
    assert evaluation_due(64, config)
    assert not evaluation_due(1, config)


def test_smoke_training_saves_step_zero_and_scheduled_milestones(tmp_path):
    """Training must retain snapshots independently of strict best selection."""
    config = _temporary_smoke_config(tmp_path)

    result = train(config)

    paths = sorted(config.milestone_checkpoint_dir.glob("step-*.pt"))
    assert [path.name for path in paths] == [
        "step-000000.pt",
        "step-000032.pt",
        "step-000064.pt",
    ]
    assert [load_policy_checkpoint(path).step for path in paths] == [0, 32, 64]
    assert result.best_checkpoint_path.exists()
    assert config.csv_path.exists()
    assert any(config.tensorboard_dir.glob("events.out.tfevents.*"))


def test_smoke_checkpoint_evaluates_for_one_complete_episode(tmp_path):
    """A milestone actor must support standalone deterministic evaluation."""
    config = _temporary_smoke_config(tmp_path)
    train(config)

    result = evaluate_checkpoint(
        config.milestone_checkpoint_dir / "step-000000.pt",
        episodes=1,
        seed=11,
    )

    assert len(result.returns) == 1
    assert np.isfinite(result.mean_return)


def test_discover_milestones_sorts_numeric_steps_and_ignores_other_files(tmp_path):
    """Batch rendering order must follow progress rather than directory order."""
    for name in (
        "step-100000.pt",
        "step-000000.pt",
        "step-020000.pt",
        "best.pt",
    ):
        (tmp_path / name).touch()

    discovered = discover_milestone_checkpoints(tmp_path)

    assert [(step, path.name) for step, path in discovered] == [
        (0, "step-000000.pt"),
        (20_000, "step-020000.pt"),
        (100_000, "step-100000.pt"),
    ]


def test_discover_milestones_rejects_duplicate_numeric_steps(tmp_path):
    """Different padding must not conceal two checkpoints for one step."""
    (tmp_path / "step-20.pt").touch()
    (tmp_path / "step-020.pt").touch()

    with np.testing.assert_raises_regex(ValueError, "Duplicate milestone step"):
        discover_milestone_checkpoints(tmp_path)


def test_video_output_uses_checkpoint_stem(tmp_path):
    """Every milestone must map to an unambiguous MP4 filename."""
    assert video_output_path(tmp_path, Path("step-020000.pt")) == (
        tmp_path / "step-020000.mp4"
    )


def test_collect_rollout_frames_stops_at_truncation_and_sums_reward():
    """Frame collection must include the initial and both transition frames."""
    frames, episode_return = collect_rollout_frames(
        TwoStepRenderEnv(),
        lambda _observation: np.array([0.0], dtype=np.float32),
        seed=4,
    )

    assert len(frames) == 3
    assert episode_return == 2.0
