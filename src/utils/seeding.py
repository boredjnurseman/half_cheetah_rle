"""Reproducible seed management for reinforcement-learning experiments."""

import random
from numbers import Integral
from typing import NamedTuple

import numpy as np
import torch

# Each value identifies one complete experiment run. SAC and DDPG should use
# the same run seeds so their results can be compared under matched randomness.
EXPERIMENT_SEEDS: tuple[int, ...] = (
    500324,
    500325,
    500326,
    500329,
    500330,
    500328,
    500327,
    500331,
    500335,
    500336,
)

# Use the final registered seed for smoke tests and other calls that do not
# explicitly select an experiment seed.
DEFAULT_RUN_SEED = EXPERIMENT_SEEDS[-1]


class SeedBundle(NamedTuple):
    """Immutable collection of seeds derived for one experiment run.

    Giving each stochastic component its own seed prevents activity in one
    component, such as replay sampling, from advancing another component's
    random-number stream.

    Attributes:
        run: User-selected seed identifying the complete experiment run.
        python: Seed for Python's global ``random`` module.
        numpy: Seed for NumPy's legacy global random-number generator.
        torch: Seed for PyTorch random-number generators on all devices.
        environment: Seed passed to Gymnasium ``env.reset`` and, when needed,
            ``env.action_space.seed``.
        replay: Seed used to construct the replay buffer's NumPy generator.
    """

    run: int
    python: int
    numpy: int
    torch: int
    environment: int
    replay: int


def _normalise_run_seed(run_seed: int) -> int:
    """Validate and return a run seed as a built-in Python integer."""

    # Boolean values are instances of int in Python, but accepting True or
    # False as experiment identifiers would almost certainly be accidental.
    if isinstance(run_seed, bool) or not isinstance(run_seed, Integral):
        raise TypeError("run_seed must be an integer")

    run_seed = int(run_seed)

    if run_seed < 0:
        raise ValueError("run_seed must be non-negative")

    return run_seed


def derive_component_seeds(run_seed: int) -> SeedBundle:
    """Deterministically derive independent component seeds from a run seed.

    The function is pure: supplying the same ``run_seed`` always returns the
    same bundle and does not modify any global random-number generator.

    Args:
        run_seed: Non-negative integer identifying an experiment run. It does
            not have to appear in ``EXPERIMENT_SEEDS``, allowing small seeds
            such as zero to be used in smoke tests.

    Returns:
        An immutable bundle containing the run seed and five derived 32-bit
        component seeds.

    Raises:
        TypeError: If ``run_seed`` is not an integer or is a boolean.
        ValueError: If ``run_seed`` is negative.
    """

    run_seed = _normalise_run_seed(run_seed)

    # SeedSequence expands one run seed into reproducible uint32 values. The
    # fixed field order forms part of this function's public reproducibility
    # contract and must not be reordered in future revisions.
    component_seeds = np.random.SeedSequence(run_seed).generate_state(
        5,
        dtype=np.uint32,
    )

    python_seed, numpy_seed, torch_seed, environment_seed, replay_seed = (
        int(seed) for seed in component_seeds
    )

    return SeedBundle(
        run=run_seed,
        python=python_seed,
        numpy=numpy_seed,
        torch=torch_seed,
        environment=environment_seed,
        replay=replay_seed,
    )


# Precompute the component seeds used when a caller does not explicitly select
# an experiment run. SeedBundle is immutable, so this shared value is safe.
DEFAULT_SEEDS = derive_component_seeds(DEFAULT_RUN_SEED)


def seed_global_generators(seeds: SeedBundle) -> None:
    """Seed Python, legacy NumPy and PyTorch global random generators.

    New NumPy code should prefer explicitly injected ``np.random.Generator``
    instances. This function still seeds NumPy's legacy global generator for
    dependencies or older code that uses functions such as ``np.random.rand``.

    PyTorch's ``manual_seed`` seeds generators on all available devices. This
    function deliberately does not enable strict deterministic algorithms,
    because doing so can affect performance and operation availability.

    Args:
        seeds: Component seeds previously produced by
            ``derive_component_seeds``.

    Raises:
        TypeError: If ``seeds`` is not a ``SeedBundle``.
    """

    if not isinstance(seeds, SeedBundle):
        raise TypeError("seeds must be a SeedBundle")

    # These calls intentionally mutate the libraries' global random states.
    # Keeping them in one clearly named boundary makes that side effect visible.
    random.seed(seeds.python)
    np.random.seed(seeds.numpy)
    torch.manual_seed(seeds.torch)
