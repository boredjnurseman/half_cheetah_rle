"""Machine-independent training compute cost, in floating-point operations (FLOPs).

Wall-clock training duration is confounded by which machine a run executed
on and by contention from other processes sharing it (this project has its
own concurrent-training-race history -- see `run_lock.py`). FLOPs, computed
analytically from network architecture and each algorithm's update
schedule, gives a compute-cost figure that depends on neither: the same
config always yields the same FLOPs count, regardless of hardware or what
else was running at the time.

Only matrix-multiply-dominated operations are counted: linear-layer
forward and backward passes through the actor and critic networks.
Activation functions, the scalar entropy-temperature update (SAC), and
Polyak target-network copies are excluded as negligible relative to the
matmuls -- these are O(width) or O(param count) elementwise operations,
several orders of magnitude below a single linear layer's
O(width_in * width_out).

All per-algorithm accounting below was verified directly against each
agent's `update`/`update_critic`/`update_actor` method, not assumed from
the algorithms' textbook descriptions -- the exact number of forward
passes through target vs. online networks, and which critics feed into
which actor's loss (SAC uses both critics' min; TD3 uses Q1 only), differ
in ways that matter for an accurate count.
"""

from collections.abc import Sequence


def _mlp_forward_flops(dims: Sequence[int], batch_size: int) -> int:
    """Return FLOPs for one forward pass through a linear-layer MLP.

    dims: layer widths in order, e.g. [obs_dim, 256, 256, action_dim] for
        a 2-hidden-layer network. Each consecutive pair is one
        `nn.Linear(d_in, d_out)`: a matrix multiply (2*d_in*d_out FLOPs,
        one multiply-add per weight) plus a bias add (d_out FLOPs).
    batch_size: number of examples processed per forward pass.
    """
    per_example = sum(
        2 * d_in * d_out + d_out for d_in, d_out in zip(dims[:-1], dims[1:])
    )
    return per_example * batch_size


def _mlp_backward_flops(forward_flops: int) -> int:
    """Return backward-pass FLOPs via the standard ~2x-forward estimate.

    Backprop computes gradients with respect to both a layer's weights
    and its inputs, each costing roughly one more forward-pass-worth of
    FLOPs -- the standard approximation used throughout deep-learning
    compute accounting (e.g. OpenAI's "AI and Compute").
    """
    return 2 * forward_flops


def actor_flops(
    obs_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int],
    batch_size: int,
    *,
    soft: bool,
) -> tuple[int, int]:
    """Return (forward_flops, backward_flops) for one actor pass.

    soft: True for SAC's stochastic `ActorNetwork` (outputs mean AND
        log_std, so its output layer is `2 * action_dim` wide); False for
        DDPG/TD3's deterministic `DDActorNetwork` (outputs `action_dim`
        directly through a final tanh).
    """
    output_dim = 2 * action_dim if soft else action_dim
    dims = [obs_dim, *hidden_dims, output_dim]
    forward = _mlp_forward_flops(dims, batch_size)
    return forward, _mlp_backward_flops(forward)


def critic_flops(
    obs_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int],
    batch_size: int,
) -> tuple[int, int]:
    """Return (forward_flops, backward_flops) for one QNetwork pass.

    Shared by SAC, DDPG, and TD3 -- all three critics use the same
    `QNetwork` architecture: concatenated (obs, action) in, hidden_dims,
    a single Q-value out.
    """
    dims = [obs_dim + action_dim, *hidden_dims, 1]
    forward = _mlp_forward_flops(dims, batch_size)
    return forward, _mlp_backward_flops(forward)


def sac_flops_per_gradient_step(
    obs_dim: int, action_dim: int, hidden_dims: Sequence[int], batch_size: int
) -> int:
    """Return total FLOPs for one SAC gradient step.

    Verified against `SACAgent.update`: 2 actor forwards (the online
    actor samples the next action for the TD target with no grad, then
    again with grad for the actor loss) + 1 actor backward; 6 critic
    forwards (2 target-critic forwards for the TD target, 2 online-critic
    forwards for the critic loss, 2 more online-critic forwards for the
    actor loss's min(Q1,Q2)) + 1 combined critic backward (`critic_loss =
    q1_loss + q2_loss` backprops through both critics in a single call).
    """
    actor_forward, actor_backward = actor_flops(
        obs_dim, action_dim, hidden_dims, batch_size, soft=True
    )
    critic_forward, critic_backward = critic_flops(
        obs_dim, action_dim, hidden_dims, batch_size
    )
    return (
        2 * actor_forward
        + actor_backward
        + 6 * critic_forward
        + 2 * critic_backward
    )


def ddpg_flops_per_gradient_step(
    obs_dim: int, action_dim: int, hidden_dims: Sequence[int], batch_size: int
) -> int:
    """Return total FLOPs for one DDPG gradient step.

    Verified against `DDPGAgent.update`: 2 actor forwards (target actor
    for the TD target, online actor for the actor loss) + 1 actor
    backward; 3 critic forwards (target critic for the TD target, online
    critic for the critic loss, online critic again for the actor loss)
    + 1 critic backward.
    """
    actor_forward, actor_backward = actor_flops(
        obs_dim, action_dim, hidden_dims, batch_size, soft=False
    )
    critic_forward, critic_backward = critic_flops(
        obs_dim, action_dim, hidden_dims, batch_size
    )
    return (
        2 * actor_forward
        + actor_backward
        + 3 * critic_forward
        + critic_backward
    )


def td3_flops_per_critic_step(
    obs_dim: int, action_dim: int, hidden_dims: Sequence[int], batch_size: int
) -> int:
    """Return FLOPs for one TD3 critic-only update.

    Verified against `TD3Agent.update_critic`: 1 target-actor forward
    (smoothed next action) + 2 target-critic forwards (min(Q1,Q2) for the
    TD target) + 2 online-critic forwards (current Q1, Q2) + 2 critic
    backwards (Q1 and Q2 are each optimised with their own separate
    `.backward()` call, but this costs the same total FLOPs as one
    combined call).
    """
    actor_forward, _ = actor_flops(
        obs_dim, action_dim, hidden_dims, batch_size, soft=False
    )
    critic_forward, critic_backward = critic_flops(
        obs_dim, action_dim, hidden_dims, batch_size
    )
    return actor_forward + 4 * critic_forward + 2 * critic_backward


def td3_flops_per_actor_step(
    obs_dim: int, action_dim: int, hidden_dims: Sequence[int], batch_size: int
) -> int:
    """Return FLOPs for one TD3 actor-and-target update.

    Verified against `TD3Agent.update_actor`: 1 actor forward (using Q1
    only, not min(Q1,Q2) -- TD3's actor loss is single-critic by design)
    + 1 critic (Q1) forward for the gradient + 1 actor backward. Runs
    only every `policy_delay` critic updates, not every gradient step.
    """
    actor_forward, actor_backward = actor_flops(
        obs_dim, action_dim, hidden_dims, batch_size, soft=False
    )
    critic_forward, _ = critic_flops(obs_dim, action_dim, hidden_dims, batch_size)
    return actor_forward + critic_forward + actor_backward


def training_flops(
    algorithm: str,
    obs_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int],
    batch_size: int,
    warmup_steps: int,
    step: int,
    policy_delay: int = 1,
) -> int:
    """Return cumulative training FLOPs at environment `step`.

    Assumes one gradient update per post-warmup environment step. This
    holds for every training loop in this project: `update_every` sets
    both the trigger interval and the batch count per trigger (see e.g.
    `scripts/sac_train.py`'s own comment on this), so the two cancel out
    to ~1 gradient step per env step after warmup; SB3's baselines use
    the matching `train_freq=1, gradient_steps=1` convention (see
    `baselines/sb3/sac_config.py`/`td3_config.py`), so this same function
    applies unchanged to the SB3 arms too.

    algorithm: one of "sac", "ddpg", "td3" (case-insensitive).
    policy_delay: only used for "td3"; ignored otherwise.

    Raises:
        ValueError: If `algorithm` is not one of the three supported.
    """
    gradient_steps = max(0, step - warmup_steps)
    key = algorithm.lower()

    if key == "sac":
        per_step = sac_flops_per_gradient_step(
            obs_dim, action_dim, hidden_dims, batch_size
        )
        return gradient_steps * per_step

    if key == "ddpg":
        per_step = ddpg_flops_per_gradient_step(
            obs_dim, action_dim, hidden_dims, batch_size
        )
        return gradient_steps * per_step

    if key == "td3":
        if policy_delay <= 0:
            raise ValueError("policy_delay must be positive.")
        critic_step = td3_flops_per_critic_step(
            obs_dim, action_dim, hidden_dims, batch_size
        )
        actor_step = td3_flops_per_actor_step(
            obs_dim, action_dim, hidden_dims, batch_size
        )
        actor_updates = gradient_steps // policy_delay
        return gradient_steps * critic_step + actor_updates * actor_step

    raise ValueError(f"Unknown algorithm for FLOPs accounting: {algorithm!r}")
