"""Train Soft Actor-Critic with uniform replay and periodic evaluation."""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

# Direct script execution adds ``scripts/`` rather than the project root to
# Python's import path. Add the root so the documented command can import src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np
import torch

from src.agents.sac_agent import SACAgent, SACUpdateResult
from src.envs.factory import make_env
from src.utils.actions import sample_normalised_action, scale_action
from src.utils.checkpoints import (
    save_policy_checkpoint,
    should_replace_best,
)
from src.utils.config import TrainingConfig, load_training_config
from src.utils.evaluation import evaluate_actor
from src.utils.metrics import MetricsWriter
from src.utils.replay_buffer import ReplayBuffer
from src.utils.seeding import (
    derive_component_seeds,
    seed_global_generators,
)


@dataclass(frozen=True)
class TrainingResult:
    """Best evaluation result and its checkpoint location."""

    best_mean_return: float
    best_step: int
    checkpoint_path: Path


def choose_device(cuda: bool) -> torch.device:
    """Select CUDA only when both requested and available."""
    return torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu")


def _space_dim(space: gym.spaces.Space) -> int:
    """Return the flattened dimension of a continuous Box space."""
    if not isinstance(space, gym.spaces.Box):
        raise TypeError(f"Unsupported space type: {type(space).__name__}")
    return int(np.prod(space.shape))


def _log_update(writer: MetricsWriter, step: int, result: SACUpdateResult) -> None:
    """Write every scalar produced by one SAC update."""
    writer.log(
        "update",
        step,
        {
            "critic_loss": result.critic_loss,
            "q1_loss": result.q1_loss,
            "q2_loss": result.q2_loss,
            "actor_loss": result.actor_loss,
            "temperature_loss": result.temperature_loss,
            "alpha": result.alpha,
        },
    )


def train(config: TrainingConfig) -> TrainingResult:
    """Run one configured training job and retain its best evaluated actor."""
    seeds = derive_component_seeds(config.seed)
    seed_global_generators(seeds)
    device = choose_device(config.cuda)
    env = make_env(config.env_id, seeds.environment, **config.env_kwargs)

    obs_dim = _space_dim(env.observation_space)
    action_dim = _space_dim(env.action_space)
    action_low = np.asarray(env.action_space.low, dtype=np.float32)
    action_high = np.asarray(env.action_space.high, dtype=np.float32)

    agent = SACAgent(
        obs_dim,
        action_dim,
        config.hidden_dims,
        config.actor_lr,
        config.critic_lr,
        config.alpha_lr,
        config.gamma,
        config.tau,
        config.initial_alpha,
        device=device,
        activation=config.activation,
    )
    replay = ReplayBuffer(
        env,
        config.replay_capacity,
        rng=np.random.default_rng(seeds.replay),
        device=device,
    )
    action_rng = np.random.default_rng(seeds.numpy)

    best_mean_return = -math.inf
    best_step = 0
    obs, _ = env.reset(seed=seeds.environment)
    episode_return = 0.0
    episode_length = 0
    latest_update: SACUpdateResult | None = None

    try:
        with MetricsWriter(config.csv_path, config.tensorboard_dir) as writer:
            for step in range(1, config.total_steps + 1):
                if step <= config.warmup_steps:
                    normalised_action = sample_normalised_action(action_dim, action_rng)
                else:
                    normalised_action = agent.select_action(obs)

                # Replay uses the actor's canonical action. Scaling occurs only
                # at the environment boundary so critic inputs remain consistent.
                env_action = scale_action(
                    normalised_action,
                    action_low,
                    action_high,
                )
                next_obs, reward, terminated, truncated, _ = env.step(env_action)
                replay.add_sample(
                    obs,
                    normalised_action,
                    reward,
                    next_obs,
                    terminated,
                )

                episode_return += float(reward)
                episode_length += 1
                obs = next_obs

                if terminated or truncated:
                    writer.log(
                        "episode",
                        step,
                        {
                            "return": episode_return,
                            "length": episode_length,
                        },
                    )
                    obs, _ = env.reset()
                    episode_return = 0.0
                    episode_length = 0

                if (
                    len(replay) >= config.batch_size
                    and step >= config.warmup_steps
                    and step % config.update_every == 0
                ):
                    latest_update = agent.update(
                        replay.select_batch(config.batch_size).batch
                    )

                if latest_update is not None and step % config.log_interval == 0:
                    _log_update(writer, step, latest_update)

                if step % config.evaluation_interval == 0 or step == config.total_steps:
                    evaluation = evaluate_actor(
                        agent.actor,
                        config.env_id,
                        config.env_kwargs,
                        action_low,
                        action_high,
                        config.evaluation_episodes,
                        seeds.environment + step,
                        device,
                    )
                    writer.log(
                        "evaluation",
                        step,
                        {
                            "mean_return": evaluation.mean_return,
                            "std_return": evaluation.std_return,
                        },
                    )
                    if should_replace_best(
                        evaluation.mean_return,
                        best_mean_return,
                    ):
                        save_policy_checkpoint(
                            config.checkpoint_path,
                            agent,
                            config,
                            action_low,
                            action_high,
                            step,
                            evaluation.mean_return,
                        )
                        best_mean_return = evaluation.mean_return
                        best_step = step
    finally:
        env.close()

    return TrainingResult(
        best_mean_return=best_mean_return,
        best_step=best_step,
        checkpoint_path=config.checkpoint_path,
    )


def main() -> None:
    """Parse the training preset and print a compact best-policy summary."""
    parser = argparse.ArgumentParser(description="Train SAC with uniform replay")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    result = train(load_training_config(args.config))
    print(
        f"best_checkpoint={result.checkpoint_path} "
        f"best_step={result.best_step} "
        f"best_mean_return={result.best_mean_return:.3f}"
    )


if __name__ == "__main__":
    main()
