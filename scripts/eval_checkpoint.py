"""Evaluate a saved actor checkpoint deterministically on complete episodes.

Works for any checkpoint produced by this project's own training scripts
(SAC or TD3) -- `load_policy_checkpoint` dispatches on the
checkpoint's own `algorithm` field, and `evaluate_actor` dispatches on
actor type (stochastic Gaussian vs deterministic), so nothing here is
SAC-specific despite that having been the only algorithm when this was
first written.
"""

import argparse
import sys
from pathlib import Path

# Direct script execution adds ``scripts/`` rather than the repository root to
# Python's import path. Add the root so the documented command can import src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.utils.checkpoints import load_policy_checkpoint
from src.utils.policy_evaluation import EvaluationResult, evaluate_actor


def evaluate_checkpoint(
    path: str | Path,
    episodes: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> EvaluationResult:
    """Load one actor and evaluate it for complete deterministically seeded episodes."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    policy = load_policy_checkpoint(path, device)
    return evaluate_actor(
        policy.actor,
        policy.env_id,
        policy.env_kwargs,
        policy.action_low,
        policy.action_high,
        episodes,
        seed,
        device,
    )


def main() -> int:
    """Parse command-line options, report returns, and enforce a threshold."""
    parser = argparse.ArgumentParser(description="Evaluate a saved policy checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int, default=500336)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    result = evaluate_checkpoint(
        args.checkpoint,
        args.episodes,
        args.seed,
        args.device,
    )
    print(f"returns={result.returns}")
    print(f"mean_return={result.mean_return:.3f} std_return={result.std_return:.3f}")
    return int(args.threshold is not None and result.mean_return < args.threshold)


if __name__ == "__main__":
    raise SystemExit(main())
