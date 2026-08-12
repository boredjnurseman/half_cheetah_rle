"""Write matching scalar metrics to CSV and TensorBoard."""

import csv
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

from torch.utils.tensorboard import SummaryWriter


class MetricsWriter:
    """Own long-form CSV and TensorBoard writers for one training run."""

    def __init__(
        self,
        csv_path: str | Path,
        tensorboard_dir: str | Path,
    ) -> None:
        """Create artifact directories and initialise both metric sinks."""
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tensorboard_path = Path(tensorboard_dir)
        tensorboard_path.mkdir(parents=True, exist_ok=True)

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

        # Flush eagerly so progress survives an interrupted long local run.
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
