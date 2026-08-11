# Pendulum SAC MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete `Pendulum-v1` SAC demonstration with smoke and full presets, periodic deterministic evaluation, best-policy checkpointing, CSV and TensorBoard metrics, and deterministic MP4 rollout generation.

**Architecture:** Keep SAC learning inside the existing `SACAgent`, with the training script owning environment interaction and uniform replay. Add focused utilities for normalised action scaling, validated configuration, evaluation-only checkpoints, deterministic evaluation, and dual CSV/TensorBoard logging. Retain the existing three-script boundary for training, evaluation, and visualization.

**Tech Stack:** Python 3.12, PyTorch 2.13+, Gymnasium 1.3+, NumPy 2.5+, PyYAML 6+, TensorBoard 2.21+, ImageIO 2.37+, pytest 9+, Ruff 0.16+

## Global Constraints

- Use `Pendulum-v1` and uniform `ReplayBuffer`; do not import or select prioritized replay.
- The actor and replay buffer use normalised actions in `[-1, 1]`; scale only the action passed to `env.step`.
- Store Gymnasium `terminated` in replay and reset episodes on `terminated or truncated`.
- Save evaluation-only `best.pt` on strict mean-return improvement; do not add resumable training state.
- A successful full run has deterministic mean return at least `-250` across five episodes.
- Record core metrics in both CSV and TensorBoard.
- Codex may run unit tests and `configs/smoke_test.yaml` only.
- The user runs full training, five-episode threshold evaluation, TensorBoard monitoring, and MP4 encoding locally.
- Do not run `configs/sac.yaml` or `scripts/visualise.py` during automated verification.
- Use British English in identifiers, docstrings, comments, CLI help, log labels, and documentation; write `normalised`, never `normalized`.
- Every touched Python module, public class, and public function must have a useful docstring describing its role or contract.
- Add concise comments to non-obvious reinforcement-learning, action-scaling, checkpoint, lifecycle, and termination/truncation logic; do not comment self-evident syntax.

---

### Task 1: Validated configuration and normalised action scaling

**Files:**
- Modify: `.gitignore`
- Create: `src/utils/config.py`
- Modify: `src/utils/actions.py`
- Modify: `configs/smoke_test.yaml`
- Modify: `configs/sac.yaml`
- Modify: `tests/test_shared_utils.py`

**Interfaces:**
- Produces: `TrainingConfig` immutable dataclass with all script-facing values flattened into typed fields.
- Produces: `load_training_config(path: str | Path) -> TrainingConfig`.
- Produces: `scale_action(normalised_action, low, high) -> np.ndarray`.
- Produces: `sample_normalised_action(action_dim, rng) -> np.ndarray`.

- [ ] **Step 1: Write failing action-scaling tests**

Add to `tests/test_shared_utils.py`:

```python
import numpy as np

from src.utils.actions import sample_normalised_action, scale_action


def test_scale_action_maps_normalised_endpoints_to_pendulum_bounds():
    low = np.array([-2.0], dtype=np.float32)
    high = np.array([2.0], dtype=np.float32)

    assert np.array_equal(scale_action(np.array([-1.0]), low, high), low)
    assert np.array_equal(scale_action(np.array([0.0]), low, high), np.array([0.0]))
    assert np.array_equal(scale_action(np.array([1.0]), low, high), high)


def test_sample_normalised_action_respects_shape_and_bounds():
    action = sample_normalised_action(3, np.random.default_rng(7))

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert np.all((-1.0 <= action) & (action <= 1.0))
```

- [ ] **Step 2: Run the scaling tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -k "action" -v`

Expected: FAIL because both functions are missing.

- [ ] **Step 3: Implement normalised action utilities**

Replace `src/utils/actions.py` with:

```python
"""Action conversion at the policy/environment boundary."""

import numpy as np
from numpy.typing import ArrayLike


def scale_action(normalised_action: ArrayLike, low: ArrayLike, high: ArrayLike) -> np.ndarray:
    normalised = np.asarray(normalised_action, dtype=np.float32)
    lower = np.asarray(low, dtype=np.float32)
    upper = np.asarray(high, dtype=np.float32)
    if normalised.shape != lower.shape or lower.shape != upper.shape:
        raise ValueError("action and bound shapes must match")
    if np.any(lower >= upper):
        raise ValueError("every action lower bound must be below its upper bound")
    return lower + 0.5 * (normalised + 1.0) * (upper - lower)


def sample_normalised_action(action_dim: int, rng: np.random.Generator) -> np.ndarray:
    if action_dim <= 0:
        raise ValueError("action_dim must be positive")
    return rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
```

- [ ] **Step 4: Run action tests and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -k "action" -v`

Expected: PASS.

- [ ] **Step 5: Write failing configuration tests**

Add this exact schema test and invalid-capacity test:

```python
from pathlib import Path

import pytest

from src.utils.config import load_training_config


def test_smoke_config_loads_complete_pendulum_contract():
    config = load_training_config(Path("configs/smoke_test.yaml"))

    assert config.env_id == "Pendulum-v1"
    assert config.total_steps == 64
    assert config.warmup_steps == 8
    assert config.batch_size == 8
    assert config.evaluation_episodes == 1
    assert config.checkpoint_path.name == "best.pt"


def test_config_rejects_batch_larger_than_replay_capacity(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(
        """
env_id: Pendulum-v1
seed: 7
env_kwargs: {}
cuda: false
model: {hidden_dims: [8], activation: relu}
optimiser: {actor_lr: 0.0003, critic_lr: 0.0003, alpha_lr: 0.0003}
sac: {gamma: 0.99, tau: 0.005, initial_alpha: 0.2}
training: {replay_capacity: 4, batch_size: 8, warmup_steps: 8, total_steps: 16, update_every: 1, log_interval: 1, evaluation_interval: 8, evaluation_episodes: 1}
artifacts: {checkpoint_path: outputs/checkpoints/test/best.pt, csv_path: outputs/metrics/test/training.csv, tensorboard_dir: outputs/tensorboard/test}
"""
    )

    with pytest.raises(ValueError, match="batch_size"):
        load_training_config(path)
```

- [ ] **Step 6: Run configuration tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -k "config" -v`

Expected: FAIL because `src.utils.config` does not exist.

- [ ] **Step 7: Implement `TrainingConfig` and validation**

Create `src/utils/config.py` with this public dataclass:

```python
@dataclass(frozen=True)
class TrainingConfig:
    env_id: str
    seed: int
    env_kwargs: dict[str, Any]
    cuda: bool
    hidden_dims: list[int]
    activation: str
    actor_lr: float
    critic_lr: float
    alpha_lr: float
    gamma: float
    tau: float
    initial_alpha: float
    replay_capacity: int
    batch_size: int
    warmup_steps: int
    total_steps: int
    update_every: int
    log_interval: int
    evaluation_interval: int
    evaluation_episodes: int
    checkpoint_path: Path
    csv_path: Path
    tensorboard_dir: Path
```

`load_training_config` must use `yaml.safe_load`, require every nested key shown in the tests, convert artifact values to `Path`, and enforce:

```python
if not config.env_id:
    raise ValueError("env_id must not be empty")
if any(width <= 0 for width in config.hidden_dims):
    raise ValueError("hidden_dims must be positive")
if any(rate <= 0 for rate in (config.actor_lr, config.critic_lr, config.alpha_lr)):
    raise ValueError("learning rates must be positive")
if not 0.0 <= config.gamma <= 1.0:
    raise ValueError("gamma must be between 0 and 1")
if not 0.0 <= config.tau <= 1.0:
    raise ValueError("tau must be between 0 and 1")
if config.initial_alpha <= 0.0:
    raise ValueError("initial_alpha must be positive")
if any(value <= 0 for value in (config.replay_capacity, config.batch_size, config.total_steps, config.update_every, config.log_interval, config.evaluation_interval, config.evaluation_episodes)):
    raise ValueError("training counts must be positive")
if config.warmup_steps < 0:
    raise ValueError("warmup_steps must be non-negative")
if config.batch_size > config.replay_capacity:
    raise ValueError("batch_size must not exceed replay_capacity")
```

- [ ] **Step 8: Replace both YAML presets with the complete schema**

Use these smoke training values:

```yaml
env_id: "Pendulum-v1"
seed: 500336
env_kwargs: {}
cuda: false
model: {hidden_dims: [32, 32], activation: "relu"}
optimiser: {actor_lr: 0.0003, critic_lr: 0.0003, alpha_lr: 0.0003}
sac: {gamma: 0.99, tau: 0.005, initial_alpha: 0.2}
training:
  replay_capacity: 128
  batch_size: 8
  warmup_steps: 8
  total_steps: 64
  update_every: 1
  log_interval: 8
  evaluation_interval: 32
  evaluation_episodes: 1
artifacts:
  checkpoint_path: "outputs/checkpoints/pendulum-smoke/best.pt"
  csv_path: "outputs/metrics/pendulum-smoke/training.csv"
  tensorboard_dir: "outputs/tensorboard/pendulum-smoke"
```

Use the same keys in `configs/sac.yaml` with `env_id: "Pendulum-v1"`, `hidden_dims: [256, 256]`, `replay_capacity: 100000`, `batch_size: 256`, `warmup_steps: 1000`, `total_steps: 100000`, `log_interval: 100`, `evaluation_interval: 5000`, `evaluation_episodes: 5`, and artifact directory name `pendulum`.

Append `outputs/` to `.gitignore` so checkpoints, CSV files, TensorBoard events, and videos produced by either preset cannot be committed accidentally.

- [ ] **Step 9: Run tests and commit Task 1**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -v`

Expected: PASS.

```bash
git add .gitignore src/utils/actions.py src/utils/config.py configs/sac.yaml configs/smoke_test.yaml tests/test_shared_utils.py
git commit -m "feat: add Pendulum action and config boundaries"
```

---

### Task 2: Evaluation-only policy checkpoints and deterministic evaluation

**Files:**
- Modify: `src/utils/checkpoints.py`
- Create: `src/utils/evaluation.py`
- Modify: `tests/test_shared_utils.py`

**Interfaces:**
- Produces: `LoadedPolicy` dataclass with actor, environment metadata, action bounds, selected step, and selected mean return.
- Produces: `save_policy_checkpoint(path, agent, config, action_low, action_high, step, mean_return) -> None`.
- Produces: `load_policy_checkpoint(path, device="cpu") -> LoadedPolicy`.
- Produces: `EvaluationResult(returns, mean_return, std_return)`.
- Produces: `evaluate_actor(actor, env_id, env_kwargs, action_low, action_high, episodes, seed, device="cpu") -> EvaluationResult`.

- [ ] **Step 1: Write the failing checkpoint round-trip test**

```python
import numpy as np

from src.agents.sac_agent import SACAgent
from src.utils.checkpoints import load_policy_checkpoint, save_policy_checkpoint
from src.utils.config import load_training_config


def test_policy_checkpoint_round_trip_preserves_deterministic_action(tmp_path):
    config = load_training_config("configs/smoke_test.yaml")
    agent = SACAgent(3, 1, [8], activation="relu")
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    expected = agent.select_action(obs, deterministic=True)
    path = tmp_path / "best.pt"

    save_policy_checkpoint(
        path, agent, config, np.array([-2.0]), np.array([2.0]), 32, -400.0
    )
    loaded = load_policy_checkpoint(path)

    assert np.allclose(loaded.select_action(obs), expected)
    assert loaded.env_id == "Pendulum-v1"
    assert loaded.step == 32
    assert loaded.mean_return == -400.0
```

- [ ] **Step 2: Run checkpoint test and verify RED**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -k "checkpoint" -v`

Expected: FAIL because checkpoint functions are missing.

- [ ] **Step 3: Implement checkpoint serialization**

Define this immutable loaded type in `src/utils/checkpoints.py`:

```python
@dataclass(frozen=True)
class LoadedPolicy:
    actor: ActorNetwork
    env_id: str
    env_kwargs: dict[str, Any]
    action_low: np.ndarray
    action_high: np.ndarray
    step: int
    mean_return: float
    device: torch.device

    def select_action(self, obs: ArrayLike) -> np.ndarray:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        with torch.no_grad():
            mu, _ = self.actor(obs_tensor)
            action, _ = sample_action(mu, torch.zeros_like(mu), deterministic=True)
        return action.squeeze(0).cpu().numpy()
```

Save a plain dictionary with `format_version=1`, actor state, actor dimensions/architecture, environment metadata, float32 bounds, step, and mean return. Create the parent directory first. Load with `torch.load(..., weights_only=True)`, reject any version other than `1`, rebuild `ActorNetwork`, load its state, move it to the requested device, and call `eval()`.

```python
def save_policy_checkpoint(
    path: str | Path,
    agent: SACAgent,
    config: TrainingConfig,
    action_low: ArrayLike,
    action_high: ArrayLike,
    step: int,
    mean_return: float,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "actor_state_dict": agent.actor.state_dict(),
            "obs_dim": agent.actor.obs_dim,
            "action_dim": agent.actor.action_dim,
            "hidden_dims": list(agent.actor.hidden_dims),
            "activation": agent.actor.activation_name,
            "env_id": config.env_id,
            "env_kwargs": config.env_kwargs,
            "action_low": torch.as_tensor(action_low, dtype=torch.float32),
            "action_high": torch.as_tensor(action_high, dtype=torch.float32),
            "step": int(step),
            "mean_return": float(mean_return),
        },
        destination,
    )


def load_policy_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> LoadedPolicy:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    payload = torch.load(source, map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    actor = ActorNetwork(
        payload["obs_dim"],
        payload["action_dim"],
        payload["hidden_dims"],
        activation=payload["activation"],
    ).to(device)
    actor.load_state_dict(payload["actor_state_dict"])
    actor.eval()
    return LoadedPolicy(
        actor=actor,
        env_id=payload["env_id"],
        env_kwargs=payload["env_kwargs"],
        action_low=payload["action_low"].cpu().numpy(),
        action_high=payload["action_high"].cpu().numpy(),
        step=int(payload["step"]),
        mean_return=float(payload["mean_return"]),
        device=torch.device(device),
    )
```

- [ ] **Step 4: Run checkpoint test and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -k "checkpoint" -v`

Expected: PASS.

- [ ] **Step 5: Write failing evaluation aggregation test**

Use an injected environment factory so the evaluator is tested without a long real rollout:

```python
from src.utils.evaluation import evaluate_policy


def test_evaluation_aggregates_complete_episode_returns():
    returns = iter([-100.0, -200.0, -300.0])

    def rollout(_episode_seed: int) -> float:
        return next(returns)

    result = evaluate_policy(rollout, episodes=3, seed=10)

    assert result.returns == (-100.0, -200.0, -300.0)
    assert result.mean_return == -200.0
    assert np.isclose(result.std_return, np.std([-100.0, -200.0, -300.0]))
```

- [ ] **Step 6: Run evaluation test and verify RED**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -k "evaluation" -v`

Expected: FAIL because `src.utils.evaluation` does not exist.

- [ ] **Step 7: Implement generic aggregation and real actor evaluation**

Create `src/utils/evaluation.py` with:

```python
@dataclass(frozen=True)
class EvaluationResult:
    returns: tuple[float, ...]
    mean_return: float
    std_return: float


def evaluate_policy(rollout: Callable[[int], float], episodes: int, seed: int) -> EvaluationResult:
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    returns = tuple(float(rollout(seed + episode)) for episode in range(episodes))
    return EvaluationResult(returns, float(np.mean(returns)), float(np.std(returns)))
```

Also implement `evaluate_actor`. Its rollout closure must create `make_env(env_id, episode_seed, **env_kwargs)`, reset with the episode seed, select deterministic normalised actions from the actor, scale with `scale_action`, accumulate rewards until `terminated or truncated`, and close the environment in `finally`.

```python
def evaluate_actor(
    actor: ActorNetwork,
    env_id: str,
    env_kwargs: dict[str, Any],
    action_low: np.ndarray,
    action_high: np.ndarray,
    episodes: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> EvaluationResult:
    def rollout(episode_seed: int) -> float:
        env = make_env(env_id, episode_seed, **env_kwargs)
        try:
            obs, _ = env.reset(seed=episode_seed)
            episode_return = 0.0
            while True:
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
                with torch.no_grad():
                    mu, _ = actor(obs_tensor)
                    normalised_action = torch.tanh(mu).squeeze(0).cpu().numpy()
                obs, reward, terminated, truncated, _ = env.step(
                    scale_action(normalised_action, action_low, action_high)
                )
                episode_return += float(reward)
                if terminated or truncated:
                    return episode_return
        finally:
            env.close()

    return evaluate_policy(rollout, episodes, seed)
```

- [ ] **Step 8: Add strict best-checkpoint selection test and helper**

Add:

```python
from src.utils.checkpoints import should_replace_best


def test_best_checkpoint_replaces_only_on_strict_improvement():
    assert should_replace_best(-249.0, -250.0)
    assert not should_replace_best(-250.0, -250.0)
    assert not should_replace_best(-251.0, -250.0)
```

Implement:

```python
def should_replace_best(candidate_return: float, best_return: float) -> bool:
    return candidate_return > best_return
```

- [ ] **Step 9: Run tests and commit Task 2**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -v`

Expected: PASS.

```bash
git add src/utils/checkpoints.py src/utils/evaluation.py tests/test_shared_utils.py
git commit -m "feat: add policy evaluation and checkpoints"
```

---

### Task 3: CSV and TensorBoard metric writer

**Files:**
- Modify: `src/utils/metrics.py`
- Modify: `tests/test_shared_utils.py`

**Interfaces:**
- Produces: `MetricsWriter(csv_path: str | Path, tensorboard_dir: str | Path)` context manager.
- Produces: `MetricsWriter.log(category: str, step: int, values: Mapping[str, float]) -> None`.

- [ ] **Step 1: Write the failing dual-output test**

```python
import csv

from src.utils.metrics import MetricsWriter


def test_metrics_writer_emits_csv_rows_and_tensorboard_event(tmp_path):
    csv_path = tmp_path / "metrics" / "training.csv"
    tensorboard_dir = tmp_path / "tensorboard"

    with MetricsWriter(csv_path, tensorboard_dir) as writer:
        writer.log("update", 8, {"critic_loss": 1.25, "alpha": 0.2})

    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows == [
        {"step": "8", "category": "update", "metric": "critic_loss", "value": "1.25"},
        {"step": "8", "category": "update", "metric": "alpha", "value": "0.2"},
    ]
    assert any(tensorboard_dir.glob("events.out.tfevents.*"))
```

- [ ] **Step 2: Run metric test and verify RED**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -k "metrics_writer" -v`

Expected: FAIL because `MetricsWriter` is missing.

- [ ] **Step 3: Implement the metric writer**

Implement a long-form CSV with header `step,category,metric,value`. Create both parent directories. In `log`, reject a negative step or empty category, write one CSV row per mapping item in insertion order, flush the CSV file, and call `SummaryWriter.add_scalar(f"{category}/{metric}", value, step)` for each value. `close` must flush/close both writers, and `__enter__`/`__exit__` must support the test's context manager.

```python
class MetricsWriter:
    def __init__(self, csv_path: str | Path, tensorboard_dir: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        Path(tensorboard_dir).mkdir(parents=True, exist_ok=True)
        self._file = self.csv_path.open("w", newline="")
        self._csv = csv.DictWriter(
            self._file, fieldnames=("step", "category", "metric", "value")
        )
        self._csv.writeheader()
        self._tensorboard = SummaryWriter(log_dir=tensorboard_dir)

    def log(self, category: str, step: int, values: Mapping[str, float]) -> None:
        if step < 0:
            raise ValueError("step must be non-negative")
        if not category:
            raise ValueError("category must not be empty")
        for metric, value in values.items():
            scalar = float(value)
            self._csv.writerow(
                {"step": step, "category": category, "metric": metric, "value": scalar}
            )
            self._tensorboard.add_scalar(f"{category}/{metric}", scalar, step)
        self._file.flush()

    def close(self) -> None:
        self._tensorboard.flush()
        self._tensorboard.close()
        self._file.close()

    def __enter__(self) -> "MetricsWriter":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
```

- [ ] **Step 4: Run tests and commit Task 3**

Run: `.venv/bin/python -m pytest tests/test_shared_utils.py -v`

Expected: PASS.

```bash
git add src/utils/metrics.py tests/test_shared_utils.py
git commit -m "feat: log SAC metrics to CSV and TensorBoard"
```

---

### Task 4: Training orchestration and inexpensive Pendulum smoke path

**Files:**
- Modify: `scripts/train.py`
- Modify: `tests/test_integration.py`

**Interfaces:**
- Consumes: `TrainingConfig`, `SACAgent`, uniform `ReplayBuffer`, action scaling, evaluation, checkpoints, and metrics.
- Produces: `TrainingResult(best_mean_return: float, best_step: int, checkpoint_path: Path)`.
- Produces: `train(config: TrainingConfig) -> TrainingResult`.
- Produces CLI: `python scripts/train.py --config PATH`.

- [ ] **Step 1: Write a failing smoke integration test**

```python
from dataclasses import replace

import numpy as np

from scripts.train import train
from src.utils.config import load_training_config


def test_tiny_pendulum_training_writes_checkpoint_and_finite_metrics(tmp_path):
    base = load_training_config("configs/smoke_test.yaml")
    config = replace(
        base,
        checkpoint_path=tmp_path / "checkpoints" / "best.pt",
        csv_path=tmp_path / "metrics" / "training.csv",
        tensorboard_dir=tmp_path / "tensorboard",
    )

    result = train(config)

    assert result.checkpoint_path.exists()
    assert result.best_step in (32, 64)
    assert np.isfinite(result.best_mean_return)
    assert config.csv_path.exists()
```

- [ ] **Step 2: Run smoke integration test and verify RED**

Run: `.venv/bin/python -m pytest tests/test_integration.py -k "tiny_pendulum" -v`

Expected: FAIL because `train` is missing.

- [ ] **Step 3: Define training result and construction helpers**

In `scripts/train.py`, define:

```python
@dataclass(frozen=True)
class TrainingResult:
    best_mean_return: float
    best_step: int
    checkpoint_path: Path


def choose_device(cuda: bool) -> torch.device:
    return torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu")


def train(config: TrainingConfig) -> TrainingResult:
    seeds = derive_component_seeds(config.seed)
    seed_global_generators(seeds)
    device = choose_device(config.cuda)
    env = make_env(config.env_id, seeds.environment, **config.env_kwargs)
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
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
```

Use `derive_component_seeds(config.seed)` and `seed_global_generators`. Construct the environment with `make_env`, derive flattened dimensions from its `Box` spaces, create `SACAgent` from config fields, and create uniform `ReplayBuffer` with `np.random.default_rng(seeds.replay)` and the selected device.

- [ ] **Step 4: Implement normalised collection and SAC updates**

For steps `1..total_steps`:

```python
if step <= config.warmup_steps:
    normalised_action = sample_normalised_action(action_dim, action_rng)
else:
    normalised_action = agent.select_action(obs)

env_action = scale_action(normalised_action, action_low, action_high)
next_obs, reward, terminated, truncated, _ = env.step(env_action)
replay.add_sample(obs, normalised_action, reward, next_obs, terminated)
```

Reset on `terminated or truncated`, logging episode return and length. When `len(replay) >= batch_size`, `step >= warmup_steps`, and `step % update_every == 0`, call `agent.update(replay.select_batch(batch_size).batch)`. At `log_interval`, log all `SACUpdateResult` fields under category `update`.

- [ ] **Step 5: Implement periodic evaluation and strict checkpoint replacement**

At `step % evaluation_interval == 0` and at the final step, call `evaluate_actor` with the configured episode count. Log mean/std under category `evaluation`. Initialize `best_mean_return = -math.inf` and `best_step = 0`; if `should_replace_best`, call `save_policy_checkpoint` and update both values.

```python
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
        {"mean_return": evaluation.mean_return, "std_return": evaluation.std_return},
    )
    if should_replace_best(evaluation.mean_return, best_mean_return):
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
```

Close the training environment and `MetricsWriter` through context managers or `try/finally`, then return `TrainingResult`.

- [ ] **Step 6: Add CLI entrypoint**

Implement `argparse` with required `--config`. Load the config, run training, and print exactly one summary line containing checkpoint path, best step, and best mean return. Keep all work inside `main()` and retain `if __name__ == "__main__": main()`.

```python
def main() -> None:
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
```

- [ ] **Step 7: Run the inexpensive smoke path**

Run: `.venv/bin/python -m pytest tests/test_integration.py -k "tiny_pendulum" -v`

Expected: PASS in seconds; no learning threshold assertion and no video encoding.

Run: `.venv/bin/python scripts/train.py --config configs/smoke_test.yaml`

Expected: exit `0`, create `outputs/checkpoints/pendulum-smoke/best.pt`, CSV metrics, and TensorBoard event files.

- [ ] **Step 8: Commit Task 4**

```bash
git add scripts/train.py tests/test_integration.py
git commit -m "feat: add Pendulum SAC training workflow"
```

---

### Task 5: Standalone evaluation and deterministic video CLIs

**Files:**
- Modify: `scripts/evaluate.py`
- Modify: `scripts/visualise.py`
- Modify: `tests/test_integration.py`

**Interfaces:**
- Produces: `evaluate_checkpoint(path, episodes, seed, device="cpu") -> EvaluationResult`.
- Produces evaluation CLI flags: `--checkpoint`, `--episodes`, `--threshold`, `--seed`, `--device`.
- Produces: `collect_rollout_frames(env, normalised_policy, seed) -> tuple[list[np.ndarray], float]`.
- Produces visualization CLI flags: `--checkpoint`, `--output`, `--seed`, `--fps`, `--device`.

- [ ] **Step 1: Write failing checkpoint-evaluation test**

```python
from scripts.evaluate import evaluate_checkpoint


def test_smoke_checkpoint_evaluates_for_one_complete_episode(tmp_path):
    config = replace(
        load_training_config("configs/smoke_test.yaml"),
        checkpoint_path=tmp_path / "best.pt",
        csv_path=tmp_path / "training.csv",
        tensorboard_dir=tmp_path / "tensorboard",
    )
    train(config)

    result = evaluate_checkpoint(config.checkpoint_path, episodes=1, seed=11)

    assert len(result.returns) == 1
    assert np.isfinite(result.mean_return)
```

- [ ] **Step 2: Run evaluation integration test and verify RED**

Run: `.venv/bin/python -m pytest tests/test_integration.py -k "checkpoint_evaluates" -v`

Expected: FAIL because `evaluate_checkpoint` is missing.

- [ ] **Step 3: Implement evaluation API and CLI**

`evaluate_checkpoint` must load `LoadedPolicy` and call `evaluate_actor` with its actor, environment metadata, and bounds. The CLI prints episode returns, mean, and standard deviation. Validate positive episodes. If `--threshold` is supplied and `mean_return < threshold`, return exit code `1`; otherwise return `0`. Call `raise SystemExit(main())` in the module guard.

```python
def evaluate_checkpoint(
    path: str | Path,
    episodes: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> EvaluationResult:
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
    parser = argparse.ArgumentParser(description="Evaluate a SAC policy")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int, default=500336)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.episodes, args.seed, args.device)
    print(f"returns={result.returns}")
    print(f"mean_return={result.mean_return:.3f} std_return={result.std_return:.3f}")
    return int(args.threshold is not None and result.mean_return < args.threshold)
```

- [ ] **Step 4: Run evaluation tests and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_integration.py -k "checkpoint_evaluates" -v`

Expected: PASS.

- [ ] **Step 5: Write a failing frame-collection test with a lightweight environment double**

```python
from scripts.visualise import collect_rollout_frames


class TwoStepRenderEnv:
    action_space = type("ActionSpace", (), {"low": np.array([-2.0]), "high": np.array([2.0])})()

    def reset(self, seed=None):
        self.steps = 0
        return np.zeros(3, dtype=np.float32), {}

    def render(self):
        return np.full((2, 3, 3), self.steps, dtype=np.uint8)

    def step(self, action):
        self.steps += 1
        return np.zeros(3, dtype=np.float32), 1.0, False, self.steps == 2, {}


def test_collect_rollout_frames_stops_at_truncation_and_sums_reward():
    frames, episode_return = collect_rollout_frames(
        TwoStepRenderEnv(), lambda _obs: np.array([0.0]), seed=4
    )

    assert len(frames) == 3
    assert episode_return == 2.0
```

- [ ] **Step 6: Run frame test and verify RED**

Run: `.venv/bin/python -m pytest tests/test_integration.py -k "rollout_frames" -v`

Expected: FAIL because `collect_rollout_frames` is missing.

- [ ] **Step 7: Implement frame collection and visualization CLI**

`collect_rollout_frames(env, normalised_policy, seed)` resets, records the initial frame, repeatedly scales deterministic normalised actions, steps, records frames, sums reward, and stops on `terminated or truncated`.

```python
def collect_rollout_frames(
    env,
    normalised_policy: Callable[[np.ndarray], np.ndarray],
    seed: int,
) -> tuple[list[np.ndarray], float]:
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    episode_return = 0.0
    while True:
        env_action = scale_action(
            normalised_policy(obs), env.action_space.low, env.action_space.high
        )
        obs, reward, terminated, truncated, _ = env.step(env_action)
        frames.append(env.render())
        episode_return += float(reward)
        if terminated or truncated:
            return frames, episode_return
```

The CLI loads the checkpoint, creates its environment with `render_mode="rgb_array"`, calls frame collection, creates the output parent directory, and writes frames with:

```python
imageio.mimsave(output_path, frames, fps=args.fps)
```

Validate `fps > 0`, close the environment in `finally`, and print output path plus episode return. Do not add video encoding to automated tests.

- [ ] **Step 8: Run tests and commit Task 5**

Run: `.venv/bin/python -m pytest tests/test_integration.py -v`

Expected: PASS.

```bash
git add scripts/evaluate.py scripts/visualise.py tests/test_integration.py
git commit -m "feat: evaluate and render Pendulum policy"
```

---

### Task 6: Final inexpensive verification and local-run handoff

**Files:**
- Verify: `src/`, `tests/`, `scripts/`, `configs/`
- Update if necessary: `README.md`

**Interfaces:**
- Produces: a verified smoke workflow and exact user-run commands for the expensive MVP outputs.

- [ ] **Step 1: Run all inexpensive automated verification**

Run:

```bash
.venv/bin/ruff format --check src tests scripts
.venv/bin/ruff check src tests scripts
.venv/bin/python -m compileall -q src scripts tests
.venv/bin/python -m pytest -q
git diff --check
```

Expected: all commands exit `0` and pytest reports zero failures.

- [ ] **Step 2: Run only the approved smoke command**

Run:

```bash
.venv/bin/python scripts/train.py --config configs/smoke_test.yaml
```

Expected: exit `0`; lightweight checkpoint, CSV, and TensorBoard artifacts exist under the `pendulum-smoke` paths.

- [ ] **Step 3: Document the user-run commands**

Add a `Pendulum SAC MVP` README section containing exactly:

```bash
# Full training — user runs locally
uv run python scripts/train.py --config configs/sac.yaml

# Monitor the full run — user runs locally
uv run tensorboard --logdir outputs/tensorboard/pendulum

# Five deterministic episodes and the agreed success threshold — user runs locally
uv run python scripts/evaluate.py \
  --checkpoint outputs/checkpoints/pendulum/best.pt \
  --episodes 5 \
  --threshold -250

# Deterministic MP4 — user runs locally
uv run python scripts/visualise.py \
  --checkpoint outputs/checkpoints/pendulum/best.pt \
  --output outputs/videos/pendulum-best.mp4
```

State directly above the block that Codex does not run these four expensive commands.

- [ ] **Step 4: Verify documentation and commit Task 6**

Run: `git diff --check`

Expected: exit `0`.

```bash
git add README.md
git commit -m "docs: add Pendulum MVP runbook"
```

## Explicitly Deferred User-Run Verification

After implementation is handed off, the user runs the full commands from Task 6. Success evidence consists of:

- `outputs/checkpoints/pendulum/best.pt` exists;
- `outputs/metrics/pendulum/training.csv` and TensorBoard events contain training/evaluation metrics;
- evaluation exits `0` with mean return at least `-250` over five episodes;
- `outputs/videos/pendulum-best.mp4` exists and shows one complete deterministic rollout.
