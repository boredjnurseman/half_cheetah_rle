"""Unit and integration tests for SB3 baseline translation and paired evaluation comparison."""

import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from baselines.sb3.compare_baselines import (
    calculate_statistics,
    run_paired_comparison,
)
from baselines.sb3.sac_config import sb3_kwargs
from src.utils.training_config import load_training_config


def test_sb3_kwargs_translation():
    """Verify that sb3_kwargs accurately translates TrainingConfig parameters."""
    config = load_training_config("configs/sac_smoke_test.yaml")
    kwargs = sb3_kwargs(config)

    assert kwargs["learning_rate"] == config.actor_lr
    assert kwargs["buffer_size"] == config.replay_capacity
    assert kwargs["learning_starts"] == config.warmup_steps
    assert kwargs["batch_size"] == config.batch_size
    assert kwargs["tau"] == config.tau
    assert kwargs["gamma"] == config.gamma
    assert kwargs["ent_coef"] == f"auto_{config.initial_alpha}"
    assert kwargs["policy_kwargs"]["net_arch"] == list(config.hidden_dims)
    assert kwargs["seed"] == config.seed


def test_sb3_kwargs_rejects_mismatched_learning_rates():
    """Verify sb3_kwargs raises ValueError when learning rates differ."""
    base_config = load_training_config("configs/sac_smoke_test.yaml")
    mismatched_config = dataclasses.replace(base_config, actor_lr=0.0003, critic_lr=0.0001)

    with pytest.raises(ValueError, match="Mismatched rates found"):
        sb3_kwargs(mismatched_config)


def test_sb3_kwargs_rejects_non_uniform_replay():
    """Verify sb3_kwargs raises ValueError when replay_sampling is not uniform."""
    base_config = load_training_config("configs/sac_smoke_test.yaml")
    per_config = dataclasses.replace(base_config, replay_sampling="prioritised")

    with pytest.raises(ValueError, match="SB3 baseline only validates uniform replay"):
        sb3_kwargs(per_config)


def test_calculate_statistics():
    """Verify mean, standard deviation, and 95% confidence interval calculations."""
    data = [100.0, 110.0, 120.0, 130.0, 140.0]
    stats = calculate_statistics(data)

    assert stats["count"] == 5
    assert np.isclose(stats["mean"], 120.0)
    assert np.isclose(stats["std"], 15.8113883)
    # 95% CI = 1.96 * (std / sqrt(5)) ~= 13.858
    assert np.isclose(stats["ci95"], 1.96 * (stats["std"] / np.sqrt(5)))


def test_run_paired_comparison_with_synthetic_csvs(tmp_path: Path):
    """Integration test verifying paired difference computation (Custom - SB3)."""
    custom_root = tmp_path / "custom"
    sb3_root = tmp_path / "sb3"

    seeds = (500324, 500325)
    steps = (0, 20000)

    # Create synthetic training.csv files for Custom agent runs
    for seed in seeds:
        custom_dir = custom_root / f"sac_uniform_relu_{seed}" / "metrics"
        custom_dir.mkdir(parents=True, exist_ok=True)
        with (custom_dir / "training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "category", "metric", "value"])
            writer.writerow([0, "evaluation", "mean_return", 50.0 + (seed - 500324)])
            writer.writerow([20000, "evaluation", "mean_return", 500.0 + (seed - 500324)])

    # Create synthetic training.csv files for SB3 baseline runs. This uses
    # a DIFFERENT prefix from the custom side ("sb3-sac_uniform_relu", not
    # "sac_uniform_relu") -- the two arms are tagged distinctly by
    # `baselines/sb3/sac_train.py`'s own `algorithm` override (`"sb3-sac"`),
    # matching the real directory names both scripts actually produce.
    for seed in seeds:
        sb3_dir = sb3_root / f"sb3-sac_uniform_relu_{seed}" / "metrics"
        sb3_dir.mkdir(parents=True, exist_ok=True)
        with (sb3_dir / "training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "category", "metric", "value"])
            writer.writerow([0, "evaluation", "mean_return", 40.0 + (seed - 500324)])
            writer.writerow([20000, "evaluation", "mean_return", 450.0 + (seed - 500324)])

    summary_rows, markdown_table = run_paired_comparison(
        custom_root=custom_root,
        sb3_root=sb3_root,
        seeds=seeds,
        milestones=steps,
        algorithm_label="SAC",
    )

    assert len(summary_rows) == 2
    # At step 0: Custom returns (50, 51), SB3 returns (40, 41) -> Paired Diffs = (10, 10)
    step0_diff = summary_rows[0]
    assert step0_diff["valid_seed_count"] == 2
    assert np.isclose(step0_diff["paired_diff_mean"], 10.0)

    # At step 20,000: Custom returns (500, 501), SB3 returns (450, 451) -> Paired Diffs = (50, 50)
    step20k_diff = summary_rows[1]
    assert np.isclose(step20k_diff["paired_diff_mean"], 50.0)

    assert "| 20,000 |" in markdown_table
