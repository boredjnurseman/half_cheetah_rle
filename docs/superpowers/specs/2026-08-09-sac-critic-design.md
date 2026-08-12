# SAC Critic Design

**Date:** 9 August 2026

**Scope:** Define the Soft Actor-Critic critic architecture and its boundary with the functional learning core.

## Design goals

- Keep parameter-owning classes small and explicit.
- Express SAC target and loss calculations as standalone functions wherever practical.
- Keep both online critics and both target critics independently visible.
- Avoid creating a cross-algorithm abstraction until the SAC and DDPG implementations agree on an identical interface.

## Critic network

`QNetwork` is a minimal `torch.nn.Module` in `src/networks/sac.py`. It owns an MLP that accepts an observation and action, concatenates them along the final dimension, and returns one scalar Q-value per transition.

Its public contract is:

```text
QNetwork(obs_dim, action_dim, hidden_dims)
forward(obs, action) -> q_value
```

For batched inputs shaped `(batch_size, obs_dim)` and `(batch_size, action_dim)`, the output shape is `(batch_size, 1)`. The network does not own an optimiser, calculate a loss, update target parameters, or sample replay data.

The initial implementation remains SAC-local. It may move unchanged to `src/networks/common.py` if the DDPG implementation later adopts the same constructor and forward contract.

## Critic instances and ownership

The SAC implementation owns four explicit instances:

- `q1` and `q2` are independently initialised online critics.
- `target_q1` starts as an exact copy of `q1`.
- `target_q2` starts as an exact copy of `q2`.

Target critic parameters have gradients disabled and are excluded from optimisers. A single critic optimiser may own the combined parameters of `q1` and `q2`; the online critics remain separate modules and produce separate estimates.

## Functional core

Standalone functions perform the SAC mathematics and receive their dependencies explicitly. The intended responsibilities are:

- `compute_td_target`: calculate the entropy-adjusted Bellman target under no-gradient evaluation.
- `compute_critic_loss`: calculate the two critic losses and their combined optimisation objective.
- `compute_actor_loss`: calculate the policy objective using the minimum online critic estimate.
- `compute_temperature_loss`: calculate the automatic entropy-temperature objective.
- `polyak_update`: apply the Polyak update from each online critic to its corresponding target.

These functions do not own networks, optimisers, replay buffers, or training counters. Optimiser operations and the unavoidable target-parameter mutation remain in a thin orchestration layer.

## Stateful shell

A thin `SACAgent` may own the actor, four critic instances, optimisers, entropy-temperature parameter, and immutable hyperparameters. Its methods coordinate action selection and optimisation while delegating mathematical calculations to the functional core. Environment interaction and replay-buffer insertion remain responsibilities of the training loop.

## Data flow

1. The training loop samples a `Batch` from the replay buffer.
2. The actor and target critics produce the inputs required for the TD target.
3. Both online critics evaluate the sampled observation-action pairs.
4. The combined critic objective updates `q1` and `q2` through the shared critic optimiser.
5. Actor and temperature objectives are calculated and updated separately.
6. `polyak_update` updates `target_q1` from `q1` and `target_q2` from `q2`.

## Validation boundary

Chauncey retains ownership of automated tests. The implementation exposes clear contracts for independent testing: output shape `(batch_size, 1)`, independent online critic parameters, initially matching online/target pairs, disabled target gradients, and pairwise Polyak updates. The replay-buffer tests remain outside this SAC critic implementation scope.

## Implementation order

1. Implement the standalone `QNetwork`.
2. Construct the two independent online critics and copied target critics.
3. Add the functional TD-target and critic-loss calculations.
4. Add actor and entropy-temperature calculations.
5. Add thin agent orchestration and training-loop integration.
