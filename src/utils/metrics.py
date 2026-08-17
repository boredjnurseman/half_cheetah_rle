"""Metric logging utilities for TensorBoard monitoring, CSV export, and run completion tracking."""

import csv
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
from torch.utils.tensorboard import SummaryWriter


def run_already_completed(
    csv_path: str | Path,
    total_steps: int,
    category: str = "evaluation",
) -> bool:
    """Return whether `csv_path` already has a row at its final step.

    `MetricsWriter` truncates its CSV on open and `save_policy_checkpoint`
    writes unconditionally, so re-running a finished config would silently
    overwrite it. A finished run always logs an "evaluation" row at exactly
    `step == total_steps`. `category` generalises this to other callers
    that use MetricsWriter with a different metric category and final-step
    convention, such as the wind-robustness sweep.
    """
    path = Path(csv_path)
    if not path.is_file():
        return False

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return any(
            row.get("category") == category and int(row.get("step", -1)) == total_steps
            for row in reader
        )


class MetricsWriter:
    """Own long-form CSV and TensorBoard writers for one training run."""

    def __init__(
        self,
        csv_path: str | Path,
        tensorboard_dir: str | Path,
        clear_existing_tensorboard: bool = False,
    ) -> None:
        """Create artifact directories and initialise both metric sinks.

        The CSV always truncates on open (`.open("w", ...)` below), but
        TensorBoard's own `SummaryWriter` never does — by default it just
        creates a new events file alongside any already in
        `tensorboard_dir`, however stale, which is exactly what produced
        confusing merged/duplicated curves after a crashed run was
        relaunched into the same directory. `clear_existing_tensorboard`
        makes this writer behave consistently with the CSV for that case:
        one MetricsWriter opening = one fresh attempt, previous attempts
        for the same target superseded.

        Leave this False (the default) when `tensorboard_dir` is
        deliberately shared across independent tools writing different
        metric categories into the same run's directory — e.g.
        `robustness/sweep.py` and `robustness/divergence.py` both log
        into the same run's tensorboard/ on purpose, so one clearing the
        other's data on open would be a regression, not a fix.
        """
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tensorboard_path = Path(tensorboard_dir)
        tensorboard_path.mkdir(parents=True, exist_ok=True)
        if clear_existing_tensorboard:
            for stale_file in tensorboard_path.glob("events.out.tfevents.*"):
                stale_file.unlink()

        self._file = self.csv_path.open("w", newline="")
        self._csv = csv.DictWriter(
            self._file,
            fieldnames=("step", "category", "metric", "value"),
        )
        self._csv.writeheader()
        self._tensorboard = SummaryWriter(log_dir=tensorboard_path)

    def log(
        self,
        category: str,
        step: int,
        values: Mapping[str, float],
    ) -> None:
        """Write scalar values under a shared category and environment step."""
        if step < 0:
            raise ValueError("step must be non-negative")
        if not category:
            raise ValueError("category must not be empty")

        for metric, value in values.items():
            scalar = float(value)
            self._csv.writerow(
                {
                    "step": step,
                    "category": category,
                    "metric": metric,
                    "value": scalar,
                }
            )
            self._tensorboard.add_scalar(f"{category}/{metric}", scalar, step)
        self._file.flush()

    def configure_custom_scalars(self, layout: dict) -> None:
        """Register a TensorBoard Custom Scalars dashboard for this writer.

        The layout uses the chart types and scalar tags accepted by
        ``SummaryWriter.add_custom_scalars``. Callers must log any explicit
        margin bounds themselves; TensorBoard only renders the supplied tags.
        """
        self._tensorboard.add_custom_scalars(layout)

    def close(self) -> None:
        """Flush and close both owned metric sinks."""
        self._tensorboard.flush()
        self._tensorboard.close()
        self._file.close()

    def __enter__(self) -> Self:
        """Return this writer for context-managed training lifecycles."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close all output handles regardless of training success."""
        self.close()


class MetricLogger:
    """Production-grade experiment logger wrapping TensorBoard and CSV logging.

    Attributes:
        log_dir: Directory where TensorBoard events and CSV summaries are written.
        writer: PyTorch SummaryWriter instance.
        csv_path: Path to the detailed evaluation metrics CSV file.
    """

    def __init__(self, log_dir: str | Path, run_name: str = "experiment") -> None:
        self.log_dir = Path(log_dir) / run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.tb_dir = self.log_dir / "tensorboard"
        self.writer = SummaryWriter(log_dir=str(self.tb_dir))

        self.csv_path = self.log_dir / "eval_metrics.csv"
        self._init_csv()

    def _init_csv(self) -> None:
        """Initialize the CSV metrics file with headers if it does not exist."""
        if not self.csv_path.exists():
            headers = [
                "step",
                "mean_return",
                "std_return",
                "mean_forward_return",
                "mean_ctrl_return",
                "mean_velocity",
                "pitch_std",
                "mean_episode_length",
            ]
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    def log_training_step(
        self,
        step: int,
        actor_loss: float | None = None,
        critic_loss: float | None = None,
        q_value: float | None = None,
        alpha: float | None = None,
    ) -> None:
        """Log training step scalar metrics to TensorBoard."""
        if critic_loss is not None:
            self.writer.add_scalar("Train/Critic_Loss", critic_loss, step)
        if actor_loss is not None:
            self.writer.add_scalar("Train/Actor_Loss", actor_loss, step)
        if q_value is not None:
            self.writer.add_scalar("Train/Mean_Q_Value", q_value, step)
        if alpha is not None:
            self.writer.add_scalar("Train/Alpha_Entropy", alpha, step)

    def log_evaluation(
        self,
        step: int,
        eval_metrics: list[dict[str, Any]],
    ) -> dict[str, float]:
        """Aggregate evaluation metrics over episodes, log to TB, and write CSV."""
        if not eval_metrics:
            return {}

        returns = [m["return"] for m in eval_metrics]
        forward_returns = [m["forward_return"] for m in eval_metrics]
        ctrl_returns = [m["ctrl_return"] for m in eval_metrics]
        velocities = [m["mean_velocity"] for m in eval_metrics]
        pitch_stds = [m["pitch_std"] for m in eval_metrics]
        lengths = [m["length"] for m in eval_metrics]

        summary = {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "mean_forward_return": float(np.mean(forward_returns)),
            "mean_ctrl_return": float(np.mean(ctrl_returns)),
            "mean_velocity": float(np.mean(velocities)),
            "pitch_std": float(np.mean(pitch_stds)),
            "mean_episode_length": float(np.mean(lengths)),
        }

        self.writer.add_scalar("Eval/Mean_Return", summary["mean_return"], step)
        self.writer.add_scalar("Eval/Std_Return", summary["std_return"], step)
        self.writer.add_scalar("Return/Forward_Reward", summary["mean_forward_return"], step)
        self.writer.add_scalar("Return/Control_Penalty", summary["mean_ctrl_return"], step)
        self.writer.add_scalar("Metrics/Average_Velocity_ms", summary["mean_velocity"], step)
        self.writer.add_scalar("Metrics/Pitch_Stability_Std", summary["pitch_std"], step)

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                step,
                summary["mean_return"],
                summary["std_return"],
                summary["mean_forward_return"],
                summary["mean_ctrl_return"],
                summary["mean_velocity"],
                summary["pitch_std"],
                summary["mean_episode_length"],
            ])

        self.writer.flush()
        return summary

    def close(self) -> None:
        """Close the PyTorch SummaryWriter."""
        self.writer.close()
