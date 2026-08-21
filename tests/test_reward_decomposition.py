"""Tests for the batch final-policy reward-decomposition exporter."""

from pathlib import Path

import pandas as pd
import pytest

from scripts.reward_decomposition import (
    discover_checkpoint_manifest,
    parse_run_metadata,
    summarise_reward_decomposition,
)


def _write_checkpoint_placeholder(root: Path, run_id: str) -> Path:
    """Create one correctly located final-checkpoint placeholder."""
    checkpoint = (
        root / run_id / "checkpoints" / "milestones" / "step-100000.pt"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    return checkpoint


def test_parse_run_metadata_recovers_factorial_condition() -> None:
    """Run-directory names must reproduce every experimental factor."""
    assert parse_run_metadata("sac_prioritised_hardtanh_500336") == {
        "run_id": "sac_prioritised_hardtanh_500336",
        "algorithm": "sac",
        "replay": "prioritised",
        "activation": "hardtanh",
        "smoothness": "non-smooth",
        "boundedness": "bounded",
        "seed": 500336,
    }


def test_discover_checkpoint_manifest_finds_only_requested_milestone(
    tmp_path: Path,
) -> None:
    """Discovery must return one validated record per final policy."""
    sac = _write_checkpoint_placeholder(
        tmp_path, "sac_uniform_relu_500324"
    )
    td3 = _write_checkpoint_placeholder(
        tmp_path, "td3_prioritised_tanh_500325"
    )
    earlier = (
        tmp_path
        / "sac_uniform_relu_500324"
        / "checkpoints"
        / "milestones"
        / "step-080000.pt"
    )
    earlier.touch()

    manifest = discover_checkpoint_manifest(tmp_path, expected_step=100_000)

    assert manifest["run_id"].tolist() == [
        "sac_uniform_relu_500324",
        "td3_prioritised_tanh_500325",
    ]
    assert manifest["checkpoint_path"].tolist() == [str(sac), str(td3)]
    assert manifest["algorithm"].tolist() == ["sac", "td3"]


def test_discover_checkpoint_manifest_rejects_duplicate_run_ids(
    tmp_path: Path,
) -> None:
    """Two files for one encoded run must not be evaluated silently."""
    run_id = "sac_uniform_relu_500324"
    _write_checkpoint_placeholder(tmp_path / "copy-a", run_id)
    _write_checkpoint_placeholder(tmp_path / "copy-b", run_id)

    with pytest.raises(ValueError, match="More than one final checkpoint"):
        discover_checkpoint_manifest(tmp_path, expected_step=100_000)


def test_summarise_reward_decomposition_uses_seed_as_independent_unit() -> None:
    """Algorithm summaries must average configurations before bootstrapping seeds."""
    rows = []
    for algorithm, algorithm_offset in [("sac", 100.0), ("td3", 0.0)]:
        for seed in [1, 2]:
            for activation, activation_offset in [("relu", 0.0), ("tanh", 20.0)]:
                run_id = f"{algorithm}_uniform_{activation}_{seed}"
                for episode in [0, 1]:
                    forward = 1_000.0 + algorithm_offset + activation_offset + seed
                    control = -100.0 - activation_offset
                    rows.append({
                        "run_id": run_id,
                        "algorithm": algorithm,
                        "replay": "uniform",
                        "activation": activation,
                        "smoothness": "non-smooth" if activation == "relu" else "smooth",
                        "boundedness": "unbounded" if activation == "relu" else "bounded",
                        "seed": seed,
                        "episode": episode,
                        "episode_seed": seed + episode,
                        "total_return": forward + control,
                        "forward_return": forward,
                        "control_return": control,
                        "absolute_control_penalty": -control,
                        "episode_length": 1_000,
                        "logged_final_return": forward + control,
                    })

    outputs = summarise_reward_decomposition(
        pd.DataFrame(rows),
        n_bootstrap=100,
        reconciliation_tolerance=1e-9,
    )

    assert len(outputs.runs) == 8
    assert len(outputs.seed_algorithm) == 4
    assert outputs.algorithm_summary["n_seeds"].tolist() == [2, 2]
    sac = outputs.algorithm_summary.set_index("algorithm").loc["sac"]
    td3 = outputs.algorithm_summary.set_index("algorithm").loc["td3"]
    assert sac["mean_forward_return"] - td3["mean_forward_return"] == 100.0
    assert outputs.validation["reconciliation_passed"].all()


def test_summarise_reward_decomposition_rejects_failed_reconciliation() -> None:
    """A non-reproduced logged return must stop export rather than be hidden."""
    episodes = pd.DataFrame([{
        "run_id": "sac_uniform_relu_1",
        "algorithm": "sac",
        "replay": "uniform",
        "activation": "relu",
        "smoothness": "non-smooth",
        "boundedness": "unbounded",
        "seed": 1,
        "episode": 0,
        "episode_seed": 1,
        "total_return": 10.0,
        "forward_return": 12.0,
        "control_return": -2.0,
        "absolute_control_penalty": 2.0,
        "episode_length": 1_000,
        "logged_final_return": 11.0,
    }])

    with pytest.raises(AssertionError, match="did not reproduce"):
        summarise_reward_decomposition(
            episodes,
            n_bootstrap=10,
            reconciliation_tolerance=1e-3,
        )
