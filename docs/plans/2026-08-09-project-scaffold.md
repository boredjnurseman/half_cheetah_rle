# RL GA2 Project Scaffold Implementation Plan

**Goal:** Add the group-approved structure-only project scaffold and make the existing README a complete environment entry point for contributors.

**Architecture:** New Python modules contain only one-line module docstrings, and new YAML files contain only scope comments. No interfaces, classes, functions, imports, configuration values, or algorithm behaviour are introduced. The README documents the already-installed dependency set and retains editor-specific environment workflows.

**Tech Stack:** Python 3.12, uv, PyTorch, Gymnasium/MuJoCo, YAML, pytest, and Ruff.

## Global Constraints

- Work on the `uv-environment` branch.
- Create structure only; do not implement SAC, DDPG, shared utilities, environment helpers, or tests.
- Use `__init__.py` for Python package initialisers.
- New Python files contain one module docstring and nothing else.
- New YAML files contain one scope comment and nothing else.
- Remove the existing empty `src/agents/base_agent.py`.
- Preserve existing files under `scripts/`, `configs/config.yaml`, and `src/__init__.py`.
- Do not create tracked `checkpoints/` or `logs/` placeholders.
- Do not change `pyproject.toml`, `uv.lock`, or the dependency graph.

---

### Task 1: Add the approved structure-only scaffold

**Files:**
- Delete: `src/agents/base_agent.py`
- Create: `configs/sac.yaml`, `configs/ddpg.yaml`
- Create: `src/agents/__init__.py`, `agent_protocol.py`, `sac_agent.py`, `ddpg_agent.py`
- Create: `src/networks/__init__.py`, `common.py`, `sac.py`, `ddpg.py`
- Create: `src/utils/__init__.py`, `replay_buffer.py`, `actions.py`, `target_updates.py`, `seeding.py`, `checkpoints.py`, `metrics.py`
- Create: `src/envs/__init__.py`, `factory.py`, `wrappers.py`
- Create: `tests/test_replay_buffer.py`, `test_shared_utils.py`, `test_agent_contract.py`, `test_sac.py`, `test_ddpg.py`, `test_integration.py`

**Interfaces:**
- Consumes: the group-approved file tree and existing `src` package.
- Produces: importable module locations with no defined runtime interfaces.

- [ ] **Step 1: Create configuration placeholders**

```yaml
# configs/sac.yaml
# SAC-specific configuration.

# configs/ddpg.yaml
# DDPG-specific configuration.
```

- [ ] **Step 2: Replace the base-agent placeholder with agent locations**

Delete `src/agents/base_agent.py` and create:

```python
# src/agents/__init__.py
"""Agent implementations and shared agent contracts."""

# src/agents/agent_protocol.py
"""Shared agent protocol location for evaluation interoperability."""

# src/agents/sac_agent.py
"""Soft Actor-Critic agent implementation location."""

# src/agents/ddpg_agent.py
"""Deep Deterministic Policy Gradient agent implementation location."""
```

- [ ] **Step 3: Create network module locations**

```python
# src/networks/__init__.py
"""Neural-network modules for the reinforcement-learning agents."""

# src/networks/common.py
"""Network components shared across reinforcement-learning algorithms."""

# src/networks/sac.py
"""Soft Actor-Critic network implementation location."""

# src/networks/ddpg.py
"""Deep Deterministic Policy Gradient network implementation location."""
```

- [ ] **Step 4: Create shared utility module locations**

```python
# src/utils/__init__.py
"""Shared reinforcement-learning utilities."""

# src/utils/replay_buffer.py
"""Replay-buffer implementation location."""

# src/utils/actions.py
"""Shared action-processing utility location."""

# src/utils/target_updates.py
"""Target-network update utility location."""

# src/utils/seeding.py
"""Reproducible seeding utility location."""

# src/utils/checkpoints.py
"""Model checkpoint utility location."""

# src/utils/metrics.py
"""Training and evaluation metrics utility location."""
```

- [ ] **Step 5: Create environment module locations**

```python
# src/envs/__init__.py
"""Environment construction and wrapper modules."""

# src/envs/factory.py
"""Gymnasium environment factory location."""

# src/envs/wrappers.py
"""Gymnasium environment wrapper location."""
```

- [ ] **Step 6: Create test module locations**

```python
# tests/test_replay_buffer.py
"""Tests for replay-buffer behaviour."""

# tests/test_shared_utils.py
"""Tests for shared reinforcement-learning utilities."""

# tests/test_agent_contract.py
"""Tests for shared agent-contract compatibility."""

# tests/test_sac.py
"""Tests for the Soft Actor-Critic implementation."""

# tests/test_ddpg.py
"""Tests for the Deep Deterministic Policy Gradient implementation."""

# tests/test_integration.py
"""Integration tests for training and evaluation workflows."""
```

- [ ] **Step 7: Verify scaffold compilation and imports**

```bash
uv run python -m compileall -q src tests
uv run python -c 'import importlib; modules = ["src.agents", "src.agents.agent_protocol", "src.agents.sac_agent", "src.agents.ddpg_agent", "src.networks", "src.networks.common", "src.networks.sac", "src.networks.ddpg", "src.utils", "src.utils.replay_buffer", "src.utils.actions", "src.utils.target_updates", "src.utils.seeding", "src.utils.checkpoints", "src.utils.metrics", "src.envs", "src.envs.factory", "src.envs.wrappers"]; [importlib.import_module(module) for module in modules]; print("scaffold imports passed")'
uv run ruff check src tests
```

Expected: compilation succeeds, `scaffold imports passed` is printed, and Ruff reports `All checks passed!`. Do not claim a passing pytest suite: the test modules intentionally contain no tests yet.

- [ ] **Step 8: Verify exact scope and commit**

```bash
test ! -e src/agents/base_agent.py
git status --short
git diff --check
git add configs/sac.yaml configs/ddpg.yaml src/agents src/networks src/utils src/envs tests
git commit -m "chore: add RL GA2 project scaffold"
```

Expected: `base_agent.py` is absent, only approved scaffold paths are changed, whitespace checks pass, and one scaffold commit is created.

---

### Task 2: Document available dependencies

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: dependencies declared in `pyproject.toml` and the existing uv/editor guide.
- Produces: a contributor-facing inventory of initially available packages and future dependency status.

- [ ] **Step 1: Add the dependency inventory before `## Editor setup`**

```markdown
## Available packages

Running `uv sync` installs the following project dependencies automatically.

### Core reinforcement learning

| Package | Purpose |
| --- | --- |
| `torch` | Tensors, neural networks, probability distributions, automatic differentiation, and optimisers |
| `gymnasium[mujoco]` | Gymnasium, MuJoCo, `Pendulum-v1`, and `HalfCheetah-v5` |
| `numpy` | Numerical arrays, observations, actions, replay data, and analysis |
| `pyyaml` | Loading YAML experiment configuration |

### Monitoring and visualisation

| Package | Purpose |
| --- | --- |
| `tensorboard` | Live metrics, loss curves, Q-values, action statistics, and run comparison |
| `matplotlib` | Learning curves, diagnostic panels, and report figures |
| `pandas` | Reading, aggregating, and comparing experiment metrics |
| `imageio` | Writing rendered rollout frames |
| `imageio-ffmpeg` | Encoding rollout videos |

### Development

| Package | Purpose |
| --- | --- |
| `pytest` | Automated testing |
| `pytest-cov` | Test coverage reporting |
| `ruff` | Formatting and linting |

`tqdm` and `stable-baselines3` are not installed initially. Stable-Baselines3 may be added later if the group chooses to use it as an external performance baseline.
```

- [ ] **Step 2: Verify README coverage**

```bash
rg -n 'torch|gymnasium\[mujoco\]|numpy|pyyaml|tensorboard|matplotlib|pandas|imageio|imageio-ffmpeg|pytest|pytest-cov|ruff|tqdm|stable-baselines3' README.md
rg -n 'PyCharm|Visual Studio Code|Spyder|Other editors|uv sync|uv run' README.md
git diff --check
```

Expected: every dependency and editor workflow is found, with no whitespace errors.

- [ ] **Step 3: Commit the README update**

```bash
git add README.md
git commit -m "docs: list available project dependencies"
```

---

### Task 3: Run final repository verification

**Files:**
- Verify only: entire repository

**Interfaces:**
- Consumes: the completed scaffold, existing uv environment, and README.
- Produces: verification evidence for direct integration into `main`.

- [ ] **Step 1: Verify the environment and RL smoke test**

```bash
uv lock --check
uv sync --locked
uv run python -c 'import torch, gymnasium, mujoco, numpy, yaml, tensorboard, matplotlib, pandas, imageio, imageio_ffmpeg; print("dependency imports passed")'
uv run python -c 'import gymnasium as gym; env = gym.make("HalfCheetah-v5"); observation, info = env.reset(seed=0); assert observation.shape == (17,); env.close(); print("HalfCheetah-v5 passed")'
```

Expected: the lockfile is current, dependency imports pass, and `HalfCheetah-v5 passed` is printed.

- [ ] **Step 2: Verify scaffold and Git scope**

```bash
uv run python -m compileall -q src tests
uv run python -c 'import importlib; modules = ["src.agents", "src.agents.agent_protocol", "src.agents.sac_agent", "src.agents.ddpg_agent", "src.networks", "src.networks.common", "src.networks.sac", "src.networks.ddpg", "src.utils", "src.utils.replay_buffer", "src.utils.actions", "src.utils.target_updates", "src.utils.seeding", "src.utils.checkpoints", "src.utils.metrics", "src.envs", "src.envs.factory", "src.envs.wrappers"]; [importlib.import_module(module) for module in modules]; print("scaffold imports passed")'
uv run ruff check .
test ! -e src/agents/base_agent.py
git diff --check origin/main...HEAD
git diff --name-status origin/main...HEAD
git status --short --branch
```

Expected: compilation and imports pass, Ruff reports `All checks passed!`, the obsolete base-agent file is absent, the working tree is clean, and only the agreed environment, scaffold, documentation, and README changes differ from `origin/main`.
