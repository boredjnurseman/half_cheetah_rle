"""Translate this project's TrainingConfig into matched SB3 TD3 kwargs."""

import numpy as np
from stable_baselines3.common.noise import NormalActionNoise

from src.networks.common import get_activation_builder
from src.utils.training_config import TrainingConfig


def sb3_kwargs(config: TrainingConfig, action_dim: int) -> dict:
    """Return SB3 `TD3(...)` constructor kwargs matched to `config`.

    Deriving these from the same `TrainingConfig` used by our own
    `TD3Agent` keeps the two implementations from silently drifting out of sync.

    action_dim: needed to build SB3's `action_noise` argument, which
        expects one Gaussian std per action dimension -- matching our
        own `TD3Agent.select_action`'s per-step N(0, act_noise^2)
        exploration noise, added identically across all action
        dimensions.

    Raises:
        ValueError: If actor_lr/critic_lr differ (SB3 exposes a single
            `learning_rate`), if replay_sampling is not "uniform" (SB3's
            baseline can only validate our uniform-replay code path), or
            if critic_loss is not "mse" (SB3's TD3 hardcodes MSE for
            both critics -- verified directly against its source, no
            constructor argument exists for Huber loss).
    """
    if config.actor_lr != config.critic_lr:
        raise ValueError(
            "Stable Baselines3 only supports a single learning_rate parameter. "
            f"Mismatched rates found: actor_lr={config.actor_lr}, "
            f"critic_lr={config.critic_lr}. "
            "Please ensure they are identical in your config."
        )

    if config.replay_sampling != "uniform":
        raise ValueError(
            "SB3 baseline only validates uniform replay; got "
            f"replay_sampling={config.replay_sampling!r}."
        )

    if config.critic_loss != "mse":
        raise ValueError(
            "Stable Baselines3's TD3 hardcodes MSE for both critics; got "
            f"critic_loss={config.critic_loss!r}."
        )

    return {
        "learning_rate": config.actor_lr,
        "buffer_size": config.replay_capacity,
        "learning_starts": config.warmup_steps,
        "batch_size": config.batch_size,
        "tau": config.tau,
        "gamma": config.gamma,
        "train_freq": 1,
        "gradient_steps": 1,
        "action_noise": NormalActionNoise(
            mean=np.zeros(action_dim),
            sigma=config.act_noise * np.ones(action_dim),
        ),
        "policy_delay": config.policy_delay,
        "target_policy_noise": config.target_noise,
        "target_noise_clip": config.noise_clip,
        "policy_kwargs": {
            "net_arch": list(config.hidden_dims),
            "activation_fn": get_activation_builder(config.activation),
        },
        "seed": config.seed,
    }
