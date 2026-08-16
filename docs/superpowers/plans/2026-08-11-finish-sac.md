# Finish SAC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a runnable, tested Soft Actor-Critic agent for HalfCheetah using uniform replay.

**Architecture:** Keep neural networks and pure loss functions in `src/networks/sac.py`. Let `SACAgent` own all network instances, optimisers, entropy temperature, and update ordering. The training loop owns environment interaction and uniform replay, extracts the sampled `Batch`, and passes only that batch into the agent.

**Tech Stack:** Python 3.12, PyTorch 2.13+, Gymnasium 1.3+, pytest 9+, Ruff 0.16+

## Global Constraints

- Merge or otherwise incorporate local ref `review/pr-2` before changing replay-facing imports.
- Use `src.utils.batch.Batch` after PR #2 is incorporated.
- Use uniform `ReplayBuffer` for every SAC run.
- Keep sampling metadata, weighting, and priority calculations outside SAC.
- Bootstrap across Gymnasium truncations and stop bootstrapping only on `terminated` transitions.
- Keep target critics outside optimisers with every target parameter's `requires_grad` set to `False`.
- HalfCheetah actions are already bounded to `[-1, 1]`, matching the actor's tanh output.

---

### Task 1: Incorporate PR #2 and restore an importable SAC module

**Files:**
- Modify: `src/networks/sac.py`
- Preserve from PR #2: `src/utils/batch.py`
- Test: `tests/test_sac.py`

**Interfaces:**
- Consumes: `Batch` from `src.utils.batch`.
- Produces: an importable `src.networks.sac` module containing definitions but no dimension-dependent global networks.

- [ ] **Step 1: Create a recoverable checkpoint and incorporate PR #2**

```bash
git add src/networks/sac.py src/envs/factory.py src/utils/replay_buffer.py
git commit -m "wip: checkpoint SAC implementation before replay changes"
git merge --no-ff review/pr-2
```

Resolve the replay-buffer conflict in favour of PR #2's split files. The current local replay-buffer changes are comments only; preserve any desired wording in `replay_buffer_base.py` after the merge.

- [ ] **Step 2: Write an import smoke test**

```python
def test_sac_module_imports_without_constructing_networks():
    from src.networks import sac

    assert sac.ActorNetwork is not None
```

- [ ] **Step 3: Run the test and verify the current module fails**

Run: `uv run pytest tests/test_sac.py::test_sac_module_imports_without_constructing_networks -v`

Expected: FAIL because module-level `QNetwork()` calls omit three required constructor arguments.

- [ ] **Step 4: Remove global critic ownership and repair imports**

At the top of `src/networks/sac.py`, retain only:

```python
from itertools import pairwise

import torch
from torch import nn

from src.utils.batch import Batch

from .common import QNetwork, get_activation_builder
```

Delete the module-level `q1`, `q2`, `target_q1`, and `target_q2` construction. Their dimensions are known only when `SACAgent` is created.

- [ ] **Step 5: Run the import test**

Run: `uv run pytest tests/test_sac.py::test_sac_module_imports_without_constructing_networks -v`

Expected: PASS.

- [ ] **Step 6: Commit the import boundary**

```bash
git add src/networks/sac.py tests/test_sac.py src/utils
git commit -m "refactor: align SAC with batch module"
```

---

### Task 2: Test and complete actor sampling and target updates

**Files:**
- Modify: `src/networks/sac.py`
- Test: `tests/test_sac.py`

**Interfaces:**
- Produces: `ActorNetwork.forward(obs) -> (mu, log_std)`.
- Produces: `sample_action(mu, log_std, deterministic=False) -> (action, log_prob)`.
- Produces: `polyak_update(target_net, online_net, tau) -> None`.

- [ ] **Step 1: Add actor and sampling tests**

```python
import pytest
import torch

from src.networks.common import QNetwork
from src.networks.sac import ActorNetwork, polyak_update, sample_action


def test_actor_shapes_bounds_and_reparameterized_gradient():
    actor = ActorNetwork(17, 6, [64, 64])
    obs = torch.randn(8, 17)
    mu, log_std = actor(obs)
    action, log_prob = sample_action(mu, log_std)

    assert mu.shape == (8, 6)
    assert log_std.shape == (8, 6)
    assert torch.all(log_std >= -20.0)
    assert torch.all(log_std <= 2.0)
    assert action.shape == (8, 6)
    assert torch.all(action.abs() <= 1.0)
    assert log_prob.shape == (8, 1)

    (-log_prob.mean()).backward()
    assert any(parameter.grad is not None for parameter in actor.parameters())


def test_deterministic_action_is_tanh_mean():
    mu = torch.tensor([[0.0, 1.0]])
    action, log_prob = sample_action(mu, torch.zeros_like(mu), deterministic=True)

    assert torch.allclose(action, torch.tanh(mu))
    assert log_prob.shape == (1, 1)


def test_polyak_update_interpolates_all_parameters():
    online = QNetwork(3, 2, [8])
    target = QNetwork(3, 2, [8])
    for parameter in online.parameters():
        parameter.data.fill_(1.0)
    for parameter in target.parameters():
        parameter.data.zero_()

    polyak_update(target, online, tau=0.25)

    assert all(torch.allclose(p, torch.full_like(p, 0.25)) for p in target.parameters())


@pytest.mark.parametrize("tau", [-0.01, 1.01])
def test_polyak_update_rejects_invalid_tau(tau):
    network = QNetwork(3, 2, [8])
    with pytest.raises(ValueError, match="tau"):
        polyak_update(network, network, tau)
```

- [ ] **Step 2: Run the focused tests**

Run: `uv run pytest tests/test_sac.py -v`

Expected: the invalid-`tau` cases fail until validation is added.

- [ ] **Step 3: Validate Polyak averaging and remove `.data` use**

```python
def polyak_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be between 0 and 1")
    with torch.no_grad():
        for target_param, online_param in zip(
            target_net.parameters(), online_net.parameters(), strict=True
        ):
            target_param.lerp_(online_param, tau)
```

- [ ] **Step 4: Format and verify**

Run: `uv run ruff format src/networks/sac.py tests/test_sac.py`

Run: `uv run pytest tests/test_sac.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the network primitives**

```bash
git add src/networks/sac.py tests/test_sac.py
git commit -m "feat: complete SAC actor primitives"
```

---

### Task 3: Separate and test the SAC learning objectives

**Files:**
- Modify: `src/networks/sac.py`
- Test: `tests/test_sac.py`

**Interfaces:**
- Produces: `compute_td_target(actor, target_q1, target_q2, batch, gamma, alpha) -> Tensor` of shape `(batch, 1)` with no gradient.
- Produces: `compute_critic_loss(q1, q2, batch, td_target) -> (total, q1_loss, q2_loss)`.
- Produces: `compute_actor_loss(actor, q1, q2, obs, alpha) -> (loss, log_prob)`.
- Produces: `compute_temperature_loss(log_alpha, log_prob, target_entropy) -> Tensor`.

- [ ] **Step 1: Add deterministic tests for the four objective functions**

Use small stub modules whose outputs are fixed tensors. Assert all of the following:

```python
assert td_target.shape == (batch_size, 1)
assert td_target.requires_grad is False
assert torch.allclose(terminated_target, reward)
assert torch.allclose(total_loss, q1_loss + q2_loss)
assert actor_loss.ndim == 0
assert temperature_loss.ndim == 0
```

- [ ] **Step 2: Run the objective tests and verify missing functions fail**

Run: `uv run pytest tests/test_sac.py -k "target or loss" -v`

Expected: FAIL on missing objective functions.

- [ ] **Step 3: Implement the TD target**

```python
def compute_td_target(actor, target_q1, target_q2, batch, gamma, alpha):
    with torch.no_grad():
        next_action, next_log_prob = sample_action(*actor(batch.next_obs))
        next_q = torch.minimum(
            target_q1(batch.next_obs, next_action),
            target_q2(batch.next_obs, next_action),
        )
        return batch.reward + gamma * (1.0 - batch.terminated.float()) * (
            next_q - alpha * next_log_prob
        )
```

- [ ] **Step 4: Implement twin-critic losses**

Calculate the mean squared error for each critic and return the combined optimisation objective plus both individual losses.

```python
def compute_critic_loss(q1, q2, batch, td_target):
    q1_error = q1(batch.obs, batch.action) - td_target
    q2_error = q2(batch.obs, batch.action) - td_target
    q1_loss = q1_error.square().mean()
    q2_loss = q2_error.square().mean()
    return q1_loss + q2_loss, q1_loss, q2_loss
```

- [ ] **Step 5: Implement actor and temperature objectives**

```python
def compute_actor_loss(actor, q1, q2, obs, alpha):
    action, log_prob = sample_action(*actor(obs))
    q_value = torch.minimum(q1(obs, action), q2(obs, action))
    return (alpha.detach() * log_prob - q_value).mean(), log_prob


def compute_temperature_loss(log_alpha, log_prob, target_entropy):
    return -(log_alpha * (log_prob + target_entropy).detach()).mean()
```

- [ ] **Step 6: Run and commit**

Run: `uv run pytest tests/test_sac.py -v`

Expected: PASS.

```bash
git add src/networks/sac.py tests/test_sac.py
git commit -m "feat: add SAC learning objectives"
```

---

### Task 4: Implement the stateful SAC agent

**Files:**
- Modify: `src/agents/sac_agent.py`
- Test: `tests/test_sac.py`
- Test: `tests/test_agent_contract.py`

**Interfaces:**
- Consumes: `Batch` from uniform replay.
- Produces: `SACAgent.select_action(obs, deterministic=False) -> np.ndarray`.
- Produces: `SACAgent.update(batch) -> SACUpdateResult` containing scalar metrics.

- [ ] **Step 1: Add ownership and update-contract tests**

Verify that:

```python
agent = SACAgent(obs_dim=17, action_dim=6, hidden_dims=[64, 64], device="cpu")
assert agent.q1 is not agent.q2
assert all(not p.requires_grad for p in agent.target_q1.parameters())
assert all(not p.requires_grad for p in agent.target_q2.parameters())
assert all(torch.equal(a, b) for a, b in zip(agent.q1.parameters(), agent.target_q1.parameters()))
assert agent.alpha.item() > 0.0
```

Construct a synthetic `Batch`, call `update`, and assert finite critic, actor, and temperature losses.

- [ ] **Step 2: Run the agent tests and verify they fail**

Run: `uv run pytest tests/test_sac.py tests/test_agent_contract.py -v`

Expected: FAIL because `SACAgent` is not implemented.

- [ ] **Step 3: Implement network and optimiser ownership**

Use this constructor contract:

```python
SACAgent(
    obs_dim: int,
    action_dim: int,
    hidden_dims: list[int],
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    alpha_lr: float = 3e-4,
    gamma: float = 0.99,
    tau: float = 0.005,
    initial_alpha: float = 0.2,
    target_entropy: float | None = None,
    device: torch.device | str = "cpu",
)
```

Create the actor and two independent online critics on `device`. Deep-copy each online critic into its target, call `requires_grad_(False)` on both targets, and create separate actor, combined-critic, and `log_alpha` optimisers. Default target entropy to `-float(action_dim)`.

Define the update return type explicitly:

```python
class SACUpdateResult(NamedTuple):
    critic_loss: float
    q1_loss: float
    q2_loss: float
    actor_loss: float
    temperature_loss: float
    alpha: float
```

- [ ] **Step 4: Implement action selection**

Convert one observation to a float32 tensor with a batch dimension, sample under `torch.no_grad()`, remove the batch dimension, and return a CPU NumPy array.

- [ ] **Step 5: Implement update ordering**

Perform one update in this exact order:

1. Compute the detached TD target.
2. Zero critic gradients, backpropagate the combined critic loss, and step the critic optimiser.
3. Temporarily disable online critic gradients, update the actor, then re-enable critic gradients.
4. Update `log_alpha` with the detached actor log probability.
5. Soft-update each target critic from its matching online critic.
6. Return scalar losses and the current alpha.

- [ ] **Step 6: Run and commit**

Run: `uv run pytest tests/test_sac.py tests/test_agent_contract.py -v`

Expected: PASS.

```bash
git add src/agents/sac_agent.py tests/test_sac.py tests/test_agent_contract.py
git commit -m "feat: implement SAC agent updates"
```

---

### Task 5: Add configuration and a minimal end-to-end training path

**Files:**
- Modify: `configs/sac.yaml`
- Modify: `src/envs/factory.py`
- Modify: `scripts/train.py`
- Test: `tests/test_integration.py`

**Interfaces:**
- Consumes: `ReplayBuffer.select_batch(batch_size).batch -> Batch` from PR #2's uniform buffer.
- Produces: a training loop that can collect, update, reset on termination or truncation, and finish a bounded smoke run.

- [ ] **Step 1: Add SAC configuration**

```yaml
env_id: HalfCheetah-v5
hidden_dims: [256, 256]
actor_lr: 0.0003
critic_lr: 0.0003
alpha_lr: 0.0003
gamma: 0.99
tau: 0.005
initial_alpha: 0.2
replay_capacity: 1000000
batch_size: 256
random_steps: 10000
total_steps: 1000000
```

- [ ] **Step 2: Remove import-time environments from the factory**

Keep only `make_env`; delete the module-level `pendulum` and `halfCheetah` instances so importing the factory does not allocate MuJoCo environments.

- [ ] **Step 3: Write a bounded integration test**

Use `Pendulum-v1`, `device="cpu"`, `hidden_dims=[32, 32]`, `batch_size=8`, and a replay capacity of 100. Collect 20 transitions, perform one agent update from `ReplayBuffer.select_batch(8)`, and assert all returned metrics are finite.

- [ ] **Step 4: Implement the training-loop boundaries**

Use `argparse` so `scripts/train.py` accepts `--config`, `--total-steps`, `--random-steps`, `--batch-size`, and `--device`. Command-line values override YAML values. The loop must:

```python
sample = replay_buffer.select_batch(batch_size)
result = agent.update(sample.batch)
```

Store `terminated` only in replay. Reset the environment when `terminated or truncated`. Use random environment actions before `random_steps`; use `agent.select_action` afterwards.

- [ ] **Step 5: Run the integration test**

Run: `uv run pytest tests/test_integration.py -v`

Expected: PASS without NaNs or shape errors.

- [ ] **Step 6: Commit the runnable path**

```bash
git add configs/sac.yaml src/envs/factory.py scripts/train.py tests/test_integration.py
git commit -m "feat: add runnable SAC training path"
```

---

### Task 6: Verify the complete implementation

**Files:**
- Verify: all modified SAC, replay-facing, factory, configuration, and test files

**Interfaces:**
- Produces: a lint-clean, test-passing SAC branch with a successful bounded environment run.

- [ ] **Step 1: Run static checks**

Run: `uv run ruff check src tests scripts`

Expected: PASS.

Run: `uv run ruff format --check src tests scripts`

Expected: PASS.

- [ ] **Step 2: Run the full test suite**

Run: `uv run pytest -q`

Expected: all tests pass and pytest reports at least one collected test.

- [ ] **Step 3: Run a short environment smoke test**

Run:

```bash
uv run python scripts/train.py --config configs/sac.yaml --total-steps 2000 --random-steps 1000 --batch-size 64 --device cpu
```

Expected: the loop completes; actor, critic, and temperature losses remain finite; replay sampling begins after 1,000 transitions.

- [ ] **Step 4: Review the diff and commit verification fixes**

```bash
git diff --check
git status --short
git add src tests scripts configs
git commit -m "test: verify SAC end-to-end training"
```

If no verification fix changed a file, omit the final commit.
