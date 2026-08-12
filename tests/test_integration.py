"""Integration tests for training and evaluation workflows."""

from dataclasses import replace

from scripts.sac_train import evaluation_due, train
from src.utils.checkpoints import load_policy_checkpoint
from src.utils.config import load_training_config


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
