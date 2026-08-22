"""Train Twin Delayed Deep Deterministic Policy Gradient."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

# A direct script receives ``scripts/`` on its import path. Add the repository
# root so the documented command can resolve the sibling ``src`` package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np
import torch

from src.agents.td3_agent import TD3Agent
from src.agents.update_result import ActorUpdateResult, CriticUpdateResult
from src.envs.factory import make_env
from src.utils.checkpoints import (
    milestone_checkpoint_path,
    save_policy_checkpoint,
    should_replace_best,
)
from src.utils.compute_cost import training_flops
from src.utils.log_metrics import MetricsWriter, run_already_completed
from src.utils.normalised_actions import sample_normalised_action, scale_action
from src.utils.policy_evaluation import EvaluationResult, evaluate_actor
from src.utils.replay_buffer.base import ReplayBufferBase
from src.utils.replay_buffer.buffer import ReplayBuffer
from src.utils.replay_buffer.prioritised import PrioritisedReplayBuffer
from src.utils.seeding import derive_component_seeds, seed_global_generators
from src.utils.training_config import TrainingConfig, load_training_config
from src.utils.training_result import TrainingResult, choose_device, evaluation_due


def _space_dim(space: gym.spaces.Space) -> int:
    """Return the flattened dimension of a continuous Box space."""
    if not isinstance(space, gym.spaces.Box):
        raise TypeError(f"Unsupported space type: {type(space).__name__}")
    return int(np.prod(space.shape))

def _log_critic_update(writer: MetricsWriter, step: int, result: CriticUpdateResult) -> None:
    """Write every scalar produced by one TD3 critic update."""
    writer.log(
        "update",
        step,
        {
            "q1_loss": result.q1_loss,
            "q2_loss": result.q2_loss,
        },
    )

def _log_actor_update(writer: MetricsWriter, step: int, result: ActorUpdateResult) -> None:
    """Write every scalar produced by one TD3 actor update."""
    writer.log(
        "update",
        step,
        {
            "actor_loss": result.actor_loss,
        },
    )

def _evaluate(
    agent: TD3Agent,
    config: TrainingConfig,
    action_low: np.ndarray,
    action_high: np.ndarray,
    evaluation_seed: int,
    device: torch.device,
) -> EvaluationResult:
    """Evaluate the current actor with one stable cross-milestone seed schedule."""
    return evaluate_actor(
        agent.actor,
        config.env_id,
        config.env_kwargs,
        action_low,
        action_high,
        config.evaluation_episodes,
        evaluation_seed,
        device,
    )

def train(config: TrainingConfig) -> TrainingResult:
    """Run one TD3 experiment with delayed actor and target updates.

    The loop stores normalised actions, performs one or more critic updates
    on each configured training trigger, and invokes the actor/target update
    only on every ``policy_delay``-th critic update. Evaluation and checkpoint
    milestones use the same deterministic actor and seeded environment schedule
    as the other custom agents.
    """
    
    seeds = derive_component_seeds(config.seed)
    seed_global_generators(seeds)
    device = choose_device(config.cuda)
    env = make_env(config.env_id, seeds.environment, **config.env_kwargs)
    
    obs_dim = _space_dim(env.observation_space)
    action_dim = _space_dim(env.action_space)
    action_low = np.asarray(env.action_space.low, dtype=np.float32)
    action_high = np.asarray(env.action_space.high, dtype=np.float32)
    
    agent = TD3Agent(
        obs_dim,
        action_dim,
        list(config.hidden_dims),
        config.actor_lr,
        config.critic_lr,
        config.gamma,
        config.tau,
        config.act_noise,
        config.target_noise,
        config.noise_seed,
        config.noise_clip,
        config.critic_loss,
        device=device,
        activation=config.activation,
    )
    policy_delay = config.policy_delay
    use_prioritised_replay = config.replay_sampling == "prioritised"
    replay: ReplayBufferBase = (
        PrioritisedReplayBuffer(
            env,
            config.replay_capacity,
            rng=np.random.default_rng(seeds.replay),
            device=device,
        )
        if use_prioritised_replay
        else ReplayBuffer(
            env,
            config.replay_capacity,
            rng=np.random.default_rng(seeds.replay),
            device=device,
        )
    )
    
    def add_transition(obs, action, reward, next_obs, terminated) -> None:
        """Insert one transition, supplying an initial priority when needed.
    
        A brand-new transition has no TD error yet — it inserts at the
        buffer's current max priority so it gets sampled (and evaluated by
        the critic) soon, rather than starting at the back of the queue.
        Uniform replay has no notion of priority, so it takes no extra arg.
        """
        if use_prioritised_replay:
            replay.add_sample(
                obs, action, reward, next_obs, terminated, replay.max_priority
            )
        else:
            replay.add_sample(obs, action, reward, next_obs, terminated)
    
    action_rng = np.random.default_rng(seeds.numpy)
    
    # Evaluation deliberately reuses the same episode seeds at every milestone
    # so policy progress is not confounded by different environment starts.
    evaluation_seed = config.seed
    best_step = 0
    milestone_paths: list[Path] = []
    observation, _ = env.reset(seed=seeds.environment)
    episode_return = 0.0
    episode_length = 0
    latest_critic_update: CriticUpdateResult | None = None
    latest_actor_update: ActorUpdateResult | None = None
    
    try:
        with MetricsWriter(config.csv_path, config.tensorboard_dir) as writer:
            initial_evaluation = _evaluate(
                agent,
                config,
                action_low,
                action_high,
                evaluation_seed,
                device,
            )
            writer.log(
                "evaluation",
                0,
                {
                    "mean_return": initial_evaluation.mean_return,
                    "std_return": initial_evaluation.std_return,
                },
            )
            writer.log("compute", 0, {"cumulative_flops": 0})
            initial_milestone = milestone_checkpoint_path(
                config.milestone_checkpoint_dir,
                0,
            )
            save_policy_checkpoint(
                initial_milestone,
                agent,
                config,
                action_low,
                action_high,
                0,
                initial_evaluation.mean_return,
                algorithm=config.algorithm,
            )
            milestone_paths.append(initial_milestone)
            save_policy_checkpoint(
                config.best_checkpoint_path,
                agent,
                config,
                action_low,
                action_high,
                0,
                initial_evaluation.mean_return,
                algorithm=config.algorithm,
            )
            best_mean_return = initial_evaluation.mean_return
            
            critic_updates = 0
            for step in range(1, config.total_steps + 1):
                if step <= config.warmup_steps:
                    # Warm-up explores uniformly before the deterministic
                    # actor is used; replay still stores normalised actions.
                    normalised_action = sample_normalised_action(action_dim, action_rng)
                else:
                    # TD3 adds Gaussian exploration noise in select_action.
                    normalised_action = agent.select_action(observation)

                # Convert the actor/replay action from [-1, 1] to environment
                # bounds only at the environment interface.
                env_action = scale_action(
                    normalised_action,
                    action_low,
                    action_high,
                )
                next_observation, reward, terminated, truncated, _ = env.step(
                    env_action
                )
                add_transition(
                    observation,
                    normalised_action,
                    reward,
                    next_observation,
                    terminated,
                )
                episode_return += float(reward)
                episode_length += 1
                observation = next_observation

                if terminated or truncated:
                    writer.log(
                        "episode",
                        step,
                        {"return": episode_return, "length": episode_length},
                    )
                    observation, _ = env.reset()
                    episode_return = 0.0
                    episode_length = 0
                    # critic_updates is NOT reset here: the policy-delay
                    # schedule counts critic updates globally across the
                    # whole training run, not per episode (see TD3's
                    # "delayed policy updates" -- the actor and target
                    # networks update every `policy_delay` critic updates
                    # regardless of episode boundaries).

                # Each trigger performs `update_every` fresh critic updates;
                # critic_updates remains global so episode boundaries cannot
                # reset the delayed-policy phase.
                if (
                    len(replay) >= config.batch_size
                    and step >= config.warmup_steps
                    and step % config.update_every == 0
                ):
                    # Pseudocode: "for u=1,...,update_frequency: B <- sample D;
                    # ...". Each iteration samples a fresh batch and performs
                    # a complete twin-critic gradient step.
                    for _ in range(config.update_every):
                        sample = replay.select_batch(config.batch_size)
                        latest_critic_update = agent.update_critic(sample.batch, sample.weights)
                        critic_updates += 1
                        if use_prioritised_replay:
                            # Refresh PER using detached TD-error magnitudes
                            # from the same batch after its critic update.
                            replay.update_priorities(
                                sample.indices, latest_critic_update.priority_errors
                            )
                        
                        # Delay the actor and all target Polyak updates until
                        # the configured number of critic updates has elapsed.
                        if critic_updates % policy_delay == 0:
                            latest_actor_update = agent.update_actor(sample.batch)

                if latest_critic_update is not None and step % config.log_interval == 0:
                    _log_critic_update(writer, step, latest_critic_update)
                
                if latest_actor_update is not None and step % config.log_interval == 0:
                    _log_actor_update(writer, step, latest_actor_update)
                
                if not evaluation_due(step, config):
                    continue

                # Evaluation is deterministic and does not alter replay or
                # update counters; checkpoints capture the current actor only.
                evaluation = _evaluate(
                    agent,
                    config,
                    action_low,
                    action_high,
                    evaluation_seed,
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
                writer.log(
                    "compute",
                    step,
                    {
                        "cumulative_flops": training_flops(
                            "td3",
                            obs_dim,
                            action_dim,
                            config.hidden_dims,
                            config.batch_size,
                            config.warmup_steps,
                            step,
                            policy_delay=policy_delay,
                        ),
                    },
                )
                if step in config.milestone_steps:
                    path = milestone_checkpoint_path(
                        config.milestone_checkpoint_dir,
                        step,
                    )
                    save_policy_checkpoint(
                        path,
                        agent,
                        config,
                        action_low,
                        action_high,
                        step,
                        evaluation.mean_return,
                        algorithm=config.algorithm,
                    )
                    milestone_paths.append(path)
                
                if should_replace_best(evaluation.mean_return, best_mean_return):
                    save_policy_checkpoint(
                        config.best_checkpoint_path,
                        agent,
                        config,
                        action_low,
                        action_high,
                        step,
                        evaluation.mean_return,
                        algorithm=config.algorithm,
                    )
                    best_mean_return = evaluation.mean_return
                    best_step = step
                
    finally:
        env.close()
    
    return TrainingResult(
        best_mean_return=best_mean_return,
        best_step=best_step,
        best_checkpoint_path=config.best_checkpoint_path,
        milestone_checkpoint_paths=tuple(milestone_paths),
    )

def main() -> None:
    """Parse a YAML preset and print a compact experiment summary."""
    parser = argparse.ArgumentParser(
        description="Train TD3 with uniform replay and policy milestones"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the config's seed, e.g. for a multi-seed sweep.",
    )
    parser.add_argument(
        "--activation",
        default=None,
        help="Override the config's activation (relu, silu, hardtanh, tanh).",
    )
    parser.add_argument(
        "--replay-sampling",
        choices=("uniform", "prioritised"),
        default=None,
        help="Override the config's replay_sampling.",
    )
    args = parser.parse_args()

    config = load_training_config(args.config)
    overrides: dict[str, object] = {"algorithm": "td3"}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.activation is not None:
        overrides["activation"] = args.activation
    if args.replay_sampling is not None:
        overrides["replay_sampling"] = args.replay_sampling
    config = replace(config, **overrides)

    if run_already_completed(config.csv_path, config.total_steps):
        print(f"skip: {config.run_dir} already completed")
        return

    result = train(config)
    print(
        f"best_checkpoint={result.best_checkpoint_path} "
        f"best_step={result.best_step} "
        f"best_mean_return={result.best_mean_return:.3f} "
        f"milestones={len(result.milestone_checkpoint_paths)}"
    )

if __name__ == "__main__":
    main()
