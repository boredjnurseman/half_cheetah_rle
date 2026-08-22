"""Report training completion across every algorithm/baseline arm.

Scans each arm's actual configured artifact root -- read from its own
config file, not a hardcoded path guess -- and, for each run directory
found, classifies it as complete, in progress (a live `.lock` held by a
running PID), or incomplete/stalled (present but neither), using the same
final-evaluation-row check `run_already_completed` uses elsewhere in this
project. Run repeatedly during a long sweep instead of counting curves in
TensorBoard by eye.

Different algorithms' configs are not guaranteed to share an artifact
root -- e.g. `configs/td3_half_cheetah.yaml` writes to
`outputs/experiments/td3/half-cheetah`, not
`outputs/experiments/half-cheetah` alongside SAC's. Deriving every root
from its config, as below, means this stays correct if a config's root
ever changes again, rather than needing another manual sync the next
time that happens.
"""

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.training_config import load_training_config


def _process_is_alive(pid: int) -> bool:
    """Return whether a process with this PID is currently running.

    Deliberately not imported from `run_lock.py`'s private helper of the
    same name -- reporting tools shouldn't reach into another module's
    underscore-prefixed internals, so this is duplicated rather than shared.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _sb3_root_for(config) -> Path:
    """Mirror baselines/sb3/*_train.py's own `_sb3_artifact_root`.

    Duplicated rather than imported: those modules import `stable_baselines3`
    at module scope, which this reporting script has no need to pay for.
    """
    return config.artifact_root.parent / f"{config.artifact_root.name}-sb3"


_sac_config = load_training_config("configs/sac_half_cheetah.yaml")
_td3_config = load_training_config("configs/td3_half_cheetah.yaml")

# {label: (search root, run-directory name prefix, expected total env steps,
#          expected run count)}. The two custom arms sweep the full 2x2x2
# factorial across 10 seeds (80 runs each); the SB3 baselines only ever
# cover one config arm (uniform/relu) across the same 10 seeds, matching
# `compare_baselines.py`'s EXPERIMENT_SEEDS -- 80 would be the wrong
# target for them, not just a smaller one.
_ARMS: dict[str, tuple[Path, str, int, int]] = {
    "sac": (_sac_config.artifact_root, "sac_", 100_000, 80),
    "td3": (_td3_config.artifact_root, "td3_", 100_000, 80),
    "sb3-sac": (_sb3_root_for(_sac_config), "sb3-sac_", 100_000, 10),
    "sb3-td3": (_sb3_root_for(_td3_config), "sb3-td3_", 100_000, 10),
}


def _is_complete(csv_path: Path, total_steps: int) -> bool:
    """Return whether `csv_path` has a final-step evaluation row."""
    if not csv_path.is_file():
        return False
    with csv_path.open(newline="") as handle:
        return any(
            row["category"] == "evaluation" and row["step"] == str(total_steps)
            for row in csv.DictReader(handle)
        )


def _run_status(run_dir: Path, total_steps: int) -> str:
    """Return "complete", "in_progress", or "incomplete" for one run."""
    csv_path = run_dir / "metrics" / "training.csv"
    if _is_complete(csv_path, total_steps):
        return "complete"

    lock_path = run_dir / ".lock"
    if lock_path.is_file():
        try:
            pid = int(lock_path.read_text().strip() or -1)
        except ValueError:
            pid = -1
        if _process_is_alive(pid):
            return "in_progress"

    return "incomplete"


def report() -> int:
    """Print a per-arm completion table; return the count still outstanding."""
    header = f"{'arm':<10} {'complete':>9} {'running':>8} {'stalled':>8} {'missing':>8} {'/ expected':>11}"
    print(header)
    print("-" * len(header))

    total_outstanding = 0
    for label, (root, prefix, total_steps, expected) in _ARMS.items():
        run_dirs = sorted(root.glob(f"{prefix}*")) if root.is_dir() else []
        run_dirs = [d for d in run_dirs if d.is_dir()]

        counts = Counter(_run_status(d, total_steps) for d in run_dirs)
        missing = max(0, expected - len(run_dirs))
        outstanding = counts["in_progress"] + counts["incomplete"] + missing
        total_outstanding += outstanding

        print(
            f"{label:<10} {counts['complete']:>9} {counts['in_progress']:>8} "
            f"{counts['incomplete']:>8} {missing:>8} {('/ ' + str(expected)):>11}"
        )

    return total_outstanding


def main() -> int:
    """Parse command-line options and report sweep progress."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    outstanding = report()
    print(f"\n{outstanding} run(s) still outstanding across all arms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
