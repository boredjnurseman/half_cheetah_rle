"""Write matching scalar metrics to CSV and TensorBoard."""

import csv
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

from torch.utils.tensorboard import SummaryWriter


def run_already_completed(csv_path: str | Path, total_steps: int) -> bool:
    """Return whether `csv_path` already has a final-step evaluation row.

    `MetricsWriter` truncates its CSV on open and `save_policy_checkpoint`
    writes unconditionally, so re-running a finished config would silently
    overwrite it. A finished run always logs an "evaluation" row at exactly
    `step == total_steps` (evaluation_due's final-step trigger fires
    unconditionally, independent of the milestone schedule), so that row's
    presence is a reliable "did this run reach the end" signal — unlike
    checking whether a checkpoint file merely exists, which happens after
    the very first evaluation regardless of whether training later died.
    """
    path = Path(csv_path)
    if not path.is_file():
        return False

    with path.open(newline="") as handle:
        return any(
            row["category"] == "evaluation" and int(row["step"]) == total_steps
            for row in csv.DictReader(handle)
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
