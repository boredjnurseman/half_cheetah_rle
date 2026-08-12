# SAC Mathematical Naming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the target-network update after Polyak averaging and connect the functional SAC helpers directly to their mathematical equations.

**Architecture:** Keep the existing functional boundary in `src/networks/sac.py`. Change only the helper name, its callers, tests, and explanatory documentation; the tensor operations and SAC update order remain unchanged.

**Tech Stack:** Python 3.12, PyTorch 2.13+, pytest 9+, Ruff 0.16+

## Global Constraints

- Rename `soft_update(target_net, online_net, tau)` to `polyak_update(target_net, online_net, tau)` without a compatibility alias.
- Preserve algorithm behaviour and the existing public signatures of every other SAC helper.
- Use British English throughout identifiers, docstrings, comments, tests, and documentation.
- Document the Polyak, Bellman-target, critic, actor, and temperature equations concisely.
- Run only unit tests and the short Pendulum smoke preset; full training, threshold evaluation, and video encoding remain local user tasks.

---

### Task 1: Align SAC helper names and docstrings with the mathematics

**Files:**
- Modify: `tests/test_sac.py`
- Modify: `src/networks/sac.py`
- Modify: `src/agents/sac_agent.py`
- Modify: `docs/superpowers/specs/2026-08-09-sac-critic-design.md`
- Modify: `docs/superpowers/plans/2026-08-11-finish-sac.md`

**Interfaces:**
- Produces: `polyak_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None`.
- Preserves: `compute_td_target`, `compute_critic_loss`, `compute_actor_loss`, and `compute_temperature_loss` signatures and behaviour.

- [ ] **Step 1: Rename the test-facing API before production code**

Change the import and both tests in `tests/test_sac.py` to use:

```python
from src.networks.sac import polyak_update


def test_polyak_update_interpolates_parameters():
    """Polyak averaging must interpolate every target parameter."""
    online = nn.Linear(3, 2)
    target = nn.Linear(3, 2)
    with torch.no_grad():
        for parameter in online.parameters():
            parameter.fill_(1.0)
        for parameter in target.parameters():
            parameter.zero_()

    polyak_update(target, online, tau=0.25)

    assert all(
        torch.allclose(parameter, torch.full_like(parameter, 0.25))
        for parameter in target.parameters()
    )


@pytest.mark.parametrize("tau", [-0.01, 1.01])
def test_polyak_update_rejects_invalid_tau(tau: float):
    """Polyak updates must reject interpolation factors outside [0, 1]."""
    network = nn.Linear(3, 2)

    with pytest.raises(ValueError, match="tau"):
        polyak_update(network, network, tau)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_sac.py -k polyak_update -q
```

Expected: collection fails because `polyak_update` is not yet exported by `src.networks.sac`.

- [ ] **Step 3: Rename the production helper and callers**

In `src/networks/sac.py`, rename the function and document the exact update:

```python
def polyak_update(
    target_net: nn.Module,
    online_net: nn.Module,
    tau: float,
) -> None:
    """Apply theta_target <- (1 - tau) theta_target + tau theta_online."""
```

Keep the existing validation, `torch.no_grad()` context, strict parameter zip,
and `target_param.lerp_(online_param, tau)` implementation unchanged. Update
`src/agents/sac_agent.py` to import and call `polyak_update` for both target
critics.

- [ ] **Step 4: Add equation mappings to functional SAC docstrings**

Use these concise contracts in `src/networks/sac.py`:

```python
"""Return r + gamma(1 - terminated)(min(Q_target) - alpha log_pi)."""
"""Return the summed twin mean-squared Bellman errors and each component."""
"""Return mean(alpha log_pi - min(Q1, Q2)) and sampled log_pi."""
"""Return -mean(log_alpha * stop_gradient(log_pi + target_entropy))."""
```

- [ ] **Step 5: Update historical project documentation**

Replace remaining prose and code references to `soft_update` with
`polyak_update` in the two listed historical design/plan files. Preserve their
meaning and British English.

- [ ] **Step 6: Run focused and complete verification**

Run:

```bash
.venv/bin/python -m pytest tests/test_sac.py -k polyak_update -q
.venv/bin/ruff format --check src tests scripts
.venv/bin/ruff check src tests scripts
.venv/bin/python -m compileall -q src scripts tests
.venv/bin/python -m pytest -q
git diff --check
```

Expected: every command exits `0`, both focused Polyak tests pass, and the full
suite reports zero failures.

- [ ] **Step 7: Run the approved smoke workflow**

Run:

```bash
.venv/bin/python scripts/train.py --config configs/smoke_test.yaml
```

Expected: exit `0` with a finite best return and recreated smoke checkpoint,
CSV, and TensorBoard artifacts.

- [ ] **Step 8: Commit the implementation**

```bash
git add src/networks/sac.py src/agents/sac_agent.py tests/test_sac.py \
  docs/superpowers/specs/2026-08-09-sac-critic-design.md \
  docs/superpowers/plans/2026-08-11-finish-sac.md \
  docs/superpowers/plans/2026-08-12-sac-mathematical-naming.md
git commit -m "refactor: name target update after Polyak averaging"
```
