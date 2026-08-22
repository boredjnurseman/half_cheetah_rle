"""Translate this project's TrainingConfig into matched SB3 SAC kwargs."""

from src.networks.common import get_activation_builder
from src.utils.training_config import TrainingConfig


def sb3_kwargs(config: TrainingConfig) -> dict:
    """Return SB3 `SAC(...)` constructor kwargs matched to `config`.

    Deriving these from the same `TrainingConfig` used by our own
    `SACAgent` keeps the two implementations from silently drifting out of sync.

    Raises:
        ValueError: If actor_lr/critic_lr/alpha_lr differ (SB3 exposes a
            single `learning_rate`), or if replay_sampling is not
            "uniform" (SB3's baseline can only validate our uniform-replay
            code path).
    """
    if not (config.actor_lr == config.critic_lr == config.alpha_lr):
        raise ValueError(
            "Stable Baselines3 only supports a single learning_rate parameter. "
            f"Mismatched rates found: actor_lr={config.actor_lr}, "
            f"critic_lr={config.critic_lr}, alpha_lr={config.alpha_lr}. "
            "Please ensure they are identical in your config."
        )

    if config.replay_sampling != "uniform":
        raise ValueError(
            "SB3 baseline only validates uniform replay; got "
            f"replay_sampling={config.replay_sampling!r}."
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
        "ent_coef": f"auto_{config.initial_alpha}",
        "policy_kwargs": {
            "net_arch": list(config.hidden_dims),
            "activation_fn": get_activation_builder(config.activation),
        },
        "seed": config.seed,
    }
