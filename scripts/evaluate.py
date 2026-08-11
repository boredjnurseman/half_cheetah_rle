"""Evaluate a saved SAC actor deterministically on complete episodes."""

import argparse
import sys
from pathlib import Path

# Direct script execution adds ``scripts/`` rather than the project root to
# Python's import path. Add the root so the documented command can import src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.utils.checkpoints import load_policy_checkpoint
from src.utils.evaluation import EvaluationResult, evaluate_actor


def evaluate_checkpoint(
    path: str | Path,
    episodes: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> EvaluationResult:
    """Load a selected actor and evaluate it for complete seeded episodes."""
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
    parser = argparse.ArgumentParser(description="Evaluate a saved SAC policy")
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

    # A threshold makes this command suitable for a local acceptance gate.
    return int(args.threshold is not None and result.mean_return < args.threshold)


if __name__ == "__main__":
    raise SystemExit(main())
