"""Process-level lock preventing two processes training the same run concurrently."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class RunAlreadyInProgress(Exception):
    """Raised when another live process already holds a run's lock."""


def _process_is_alive(pid: int) -> bool:
    """Return whether a process with this PID is currently running."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but owned by someone else -- still alive from our perspective.
        return True
    return True


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """Acquire an exclusive lock for `run_dir`, releasing it on exit.

    Guards against two processes concurrently training the same config --
    e.g. the same sweep loop launched in two terminals. `run_already_completed`
    only catches a config that has *already finished*; it has no way to
    detect that another process is *currently* training the same
    not-yet-finished config, since it's a single snapshot check with no
    memory between calls. This is what actually closes that gap.

    A stale lock left behind by a process that crashed or was killed
    without cleaning up (its recorded PID no longer running) is detected
    via `os.kill(pid, 0)` and reclaimed automatically, rather than
    blocking forever on a lock nobody still holds.

    Raises:
        RunAlreadyInProgress: If another live process currently holds
            this run's lock.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".lock"

    try:
        handle = lock_path.open("x")
    except FileExistsError:
        existing_pid = int(lock_path.read_text().strip() or -1)
        if _process_is_alive(existing_pid):
            raise RunAlreadyInProgress(
                f"{run_dir} is already being trained by PID {existing_pid}."
            ) from None
        # Stale lock from a process that died without cleaning up --
        # safe to reclaim.
        handle = lock_path.open("w")

    with handle:
        handle.write(str(os.getpid()))

    try:
        yield
    finally:
        lock_path.unlink(missing_ok=True)
