# SAC Experiment Scripts and Milestone Videos Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add YAML-driven SAC training, evaluation, and visualisation entry points that save deterministic policy milestones at steps 0, 20k, 40k, 60k, 80k, and 100k for a local HalfCheetah comparison run.

**Architecture:** Keep `SACAgent` responsible only for SAC inference and gradient updates. Shared utilities own configuration, action scaling, evaluation-only checkpoints, deterministic evaluation, and metrics; `sac_train.py` owns the environment/replay loop; `sac_visualise.py` renders saved actors after training rather than during it.

**Tech Stack:** Python 3.12, PyTorch 2.13+, Gymnasium 1.3+ with `mujoco` and `classic-control`, NumPy 2.5+, PyYAML 6+, TensorBoard 2.21+, ImageIO 2.37+, pytest 9+, Ruff 0.16+

## Global Constraints

- Use uniform `ReplayBuffer` only in SAC; do not import or select prioritised replay.
- SAC training actions remain stochastic; milestone evaluation and videos use deterministic `tanh(mu)` actions.
- Store normalised actions in replay and scale only the action passed to `env.step`.
- Store Gymnasium `terminated` in replay and reset or stop rollouts on `terminated or truncated`.
- Save evaluation-only actor checkpoints; do not add resumable optimiser or replay state.
- Use the same evaluation and video seed at every milestone.
- Rename scripts without compatibility wrappers: `sac_train.py`, `sac_eval.py`, and `sac_visualise.py` are the only SAC entry points.
- Use British English in identifiers, docstrings, comments, CLI help, log labels, and documentation.
- Every touched Python module, class, function, and test has a useful docstring; comments explain non-obvious RL and lifecycle logic.
- Codex runs tests and the short smoke preset only. The user runs full HalfCheetah training and MP4 encoding locally.

---

### Task 1: Shared SAC experiment boundaries

**Files:**
- Create: `src/utils/config.py`
- Modify: `src/utils/actions.py`
- Modify: `src/utils/checkpoints.py`
- Create: `src/utils/evaluation.py`
- Modify: `src/utils/metrics.py`
- Modify: `tests/test_shared_utils.py`

**Interfaces:**
- Produces: `TrainingConfig` and `load_training_config(path) -> TrainingConfig`.
- Produces: `scale_action(normalised_action, low, high) -> np.ndarray` and `sample_normalised_action(action_dim, rng) -> np.ndarray`.
- Produces: `LoadedPolicy`, `save_policy_checkpoint`, `load_policy_checkpoint`, `milestone_checkpoint_path`, and `should_replace_best`.
- Produces: `EvaluationResult`, `evaluate_policy`, and `evaluate_actor`.
- Produces: `MetricsWriter` for long-form CSV and TensorBoard scalars.

- [ ] **Step 1: Write failing configuration and milestone-path tests**

Replace `tests/test_shared_utils.py` with a documented module and add:

```python
from pathlib import Path

import pytest

from src.utils.checkpoints import milestone_checkpoint_path
from src.utils.config import load_training_config


def test_half_cheetah_config_defines_six_policy_milestones():
    """The full preset must describe the agreed six-policy comparison."""
    config = load_training_config("configs/sac_half_cheetah.yaml")

    assert config.env_id == "HalfCheetah-v5"
    assert config.total_steps == 100_000
    assert config.milestone_steps == (0, 20_000, 40_000, 60_000, 80_000, 100_000)
    assert config.run_dir == Path(
        "outputs/experiments/half-cheetah/seed-500336"
    )
    assert config.best_checkpoint_path == (
        config.run_dir / "checkpoints" / "best.pt"
    )


@pytest.mark.parametrize(
    "milestones",
    [[20, 40], [0, 40, 20], [0, 20, 20], [0, 120]],
)
def test_config_rejects_invalid_milestone_schedule(tmp_path, milestones):
    """Milestones must begin at zero and increase uniquely within the run."""
    path = tmp_path / "invalid.yaml"
    path.write_text(_config_yaml(total_steps=100, milestone_steps=milestones))

    with pytest.raises(ValueError, match="milestone_steps"):
        load_training_config(path)


def test_milestone_checkpoint_path_zero_pads_the_step(tmp_path):
    """Lexical filenames must also describe chronological milestone order."""
    assert milestone_checkpoint_path(tmp_path, 20_000) == tmp_path / "step-020000.pt"
```

Define `_config_yaml` in the test module as a complete literal YAML fixture containing every required configuration section and substituting only `total_steps` and `milestone_steps`. It must set `artifacts.root` to a temporary path and must not derive expectations through production helpers.

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_shared_utils.py -k "config or milestone_checkpoint_path" -q
```

Expected: collection fails because `src.utils.config` and `milestone_checkpoint_path` do not exist.

- [ ] **Step 3: Implement typed configuration loading and validation**

Create `src/utils/config.py` with this immutable contract:

```python
@dataclass(frozen=True)
class TrainingConfig:
    """Validated experiment settings consumed by SAC entry points."""

    env_id: str
    seed: int
    env_kwargs: dict[str, Any]
    cuda: bool
    hidden_dims: tuple[int, ...]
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
    milestone_steps: tuple[int, ...]
    artifact_root: Path

    @property
    def run_dir(self) -> Path:
        """Return the environment run directory derived from the seed."""
        return self.artifact_root / f"seed-{self.seed}"

    @property
    def best_checkpoint_path(self) -> Path:
        """Return the selected-policy checkpoint path for this seed."""
        return self.run_dir / "checkpoints" / "best.pt"

    @property
    def milestone_checkpoint_dir(self) -> Path:
        """Return the policy-milestone directory for this seed."""
        return self.run_dir / "checkpoints" / "milestones"

    @property
    def csv_path(self) -> Path:
        """Return the long-form metric path for this seed."""
        return self.run_dir / "metrics" / "training.csv"

    @property
    def tensorboard_dir(self) -> Path:
        """Return the TensorBoard log directory for this seed."""
        return self.run_dir / "tensorboard"
```

`load_training_config` must parse the `model`, `optimiser`, `sac`, `training`, `evaluation`, and `artifacts` mappings. The only artifact input is `artifacts.root`; all concrete paths are derived properties incorporating `seed`. `_validate_training_config` must reject empty environment/model values, non-positive learning rates and counts, `gamma` or `tau` outside `[0, 1]`, non-positive alpha, batch size above replay capacity, negative warm-up, and any milestone list that is empty, omits step zero, is not strictly increasing, contains duplicates, or exceeds `total_steps`.

- [ ] **Step 4: Write failing action/checkpoint/evaluation/metrics tests**

Add real-behaviour tests to `tests/test_shared_utils.py`:

```python
def test_scale_action_maps_normalised_endpoints_to_half_cheetah_bounds():
    """The canonical policy range must span arbitrary environment bounds."""
    low = np.array([-2.0, -1.0], dtype=np.float32)
    high = np.array([2.0, 3.0], dtype=np.float32)

    assert np.array_equal(scale_action(np.array([-1.0, -1.0]), low, high), low)
    assert np.array_equal(scale_action(np.array([1.0, 1.0]), low, high), high)


def test_policy_checkpoint_round_trip_preserves_deterministic_action(tmp_path):
    """A saved actor must reproduce deterministic inference and metadata."""
    config = load_training_config("configs/sac_smoke_test.yaml")
    agent = SACAgent(3, 1, [8], activation="relu")
    observation = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    expected = agent.select_action(observation, deterministic=True)
    path = tmp_path / "step-000000.pt"

    save_policy_checkpoint(path, agent, config, [-2.0], [2.0], 0, -500.0)
    loaded = load_policy_checkpoint(path)

    assert np.allclose(loaded.select_action(observation), expected)
    assert loaded.step == 0
    assert loaded.mean_return == -500.0


def test_evaluation_uses_distinct_episode_seeds_and_aggregates_returns():
    """Evaluation must aggregate every complete deterministically seeded episode."""
    seen = []

    def rollout(seed):
        seen.append(seed)
        return float(seed)

    result = evaluate_policy(rollout, episodes=3, seed=10)

    assert seen == [10, 11, 12]
    assert result.returns == (10.0, 11.0, 12.0)
    assert result.mean_return == 11.0


def test_metrics_writer_emits_csv_and_tensorboard_outputs(tmp_path):
    """Every scalar must be available in portable and live formats."""
    csv_path = tmp_path / "metrics.csv"
    tensorboard_dir = tmp_path / "tensorboard"

    with MetricsWriter(csv_path, tensorboard_dir) as writer:
        writer.log("evaluation", 0, {"mean_return": -500.0})

    assert csv_path.read_text().splitlines() == [
        "step,category,metric,value",
        "0,evaluation,mean_return,-500.0",
    ]
    assert any(tensorboard_dir.glob("events.out.tfevents.*"))
```

- [ ] **Step 5: Run the new utility tests and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_shared_utils.py -q
```

Expected: failures identify the unimplemented action, checkpoint, evaluation, and metrics contracts.

- [ ] **Step 6: Implement the shared utilities**

Implement action scaling as the affine map:

```python
return lower + 0.5 * (action + 1.0) * (upper - lower)
```

Validate identical shapes and strictly ordered bounds. Warm-up sampling uses `rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)` and rejects non-positive dimensions.

Checkpoint payloads use `format_version=1`, actor state and architecture, environment metadata, tensor action bounds, step, and mean return. Load with `weights_only=True`, reconstruct `ActorNetwork`, call `eval()`, and expose deterministic `LoadedPolicy.select_action`. Add:

```python
def milestone_checkpoint_path(directory: str | Path, step: int) -> Path:
    """Return a zero-padded milestone checkpoint path."""
    if step < 0:
        raise ValueError("step must be non-negative")
    return Path(directory) / f"step-{step:06d}.pt"
```

`evaluate_actor` creates and closes one environment per episode, uses `tanh(mean)`, scales only at `env.step`, sums rewards, and stops on `terminated or truncated`. `MetricsWriter` writes `step,category,metric,value` CSV rows, mirrors scalars to TensorBoard, flushes both outputs, and closes resources through a context manager.

- [ ] **Step 7: Run Task 1 verification and commit**

Run:

```bash
.venv/bin/python -m pytest tests/test_shared_utils.py -q
.venv/bin/ruff check src/utils tests/test_shared_utils.py
git diff --check
```

Expected: all commands exit `0`.

Commit:

```bash
git add src/utils/config.py src/utils/actions.py src/utils/checkpoints.py \
  src/utils/evaluation.py src/utils/metrics.py tests/test_shared_utils.py
git commit -m "feat: add SAC experiment utilities"
```

---

### Task 2: Milestone-aware SAC training

**Files:**
- Delete: `scripts/train.py`
- Create: `scripts/sac_train.py`
- Modify: `tests/test_integration.py`

**Interfaces:**
- Consumes: `TrainingConfig`, `SACAgent`, uniform `ReplayBuffer`, `evaluate_actor`, `save_policy_checkpoint`, `milestone_checkpoint_path`, and `MetricsWriter`.
- Produces: `TrainingResult`, `evaluation_due(step, config) -> bool`, and `train(config) -> TrainingResult`.

- [ ] **Step 1: Write failing milestone-training integration tests**

Add these tests to `tests/test_integration.py`:

```python
from dataclasses import replace

from scripts.sac_train import evaluation_due, train
from src.utils.checkpoints import load_policy_checkpoint
from src.utils.config import load_training_config


def _temporary_smoke_config(tmp_path):
    """Redirect every smoke artifact into one isolated test directory."""
    return replace(
        load_training_config("configs/sac_smoke_test.yaml"),
        artifact_root=tmp_path,
    )


def test_evaluation_due_combines_interval_milestone_and_final_steps():
    """One predicate must avoid duplicate evaluation at overlapping schedules."""
    config = load_training_config("configs/sac_smoke_test.yaml")

    assert evaluation_due(0, config)
    assert evaluation_due(16, config)
    assert evaluation_due(32, config)
    assert evaluation_due(64, config)
    assert not evaluation_due(1, config)


def test_smoke_training_saves_step_zero_and_scheduled_milestones(tmp_path):
    """Training must retain snapshots independently of strict best selection."""
    config = _temporary_smoke_config(tmp_path)

    result = train(config)

    paths = sorted(config.milestone_checkpoint_dir.glob("step-*.pt"))
    assert [path.name for path in paths] == [
        "step-000000.pt",
        "step-000032.pt",
        "step-000064.pt",
    ]
    assert [load_policy_checkpoint(path).step for path in paths] == [0, 32, 64]
    assert result.best_checkpoint_path.exists()
    assert config.csv_path.exists()
    assert any(config.tensorboard_dir.glob("events.out.tfevents.*"))
```

The smoke preset used here defines `evaluation_interval: 16` and `milestone_steps: [0, 32, 64]`, proving that milestone and interval schedules can overlap without duplicate work.

- [ ] **Step 2: Run the training tests and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_integration.py -k "evaluation_due or smoke_training" -q
```

Expected: collection fails because `scripts.sac_train` does not exist.

- [ ] **Step 3: Implement `scripts/sac_train.py`**

Add direct-script project-root bootstrapping before project imports. Define:

```python
@dataclass(frozen=True)
class TrainingResult:
    """Selected best policy and milestone outputs from one training run."""

    best_mean_return: float
    best_step: int
    best_checkpoint_path: Path
    milestone_checkpoint_paths: tuple[Path, ...]


def evaluation_due(step: int, config: TrainingConfig) -> bool:
    """Return whether interval, milestone, or final evaluation is due."""
    return (
        step in config.milestone_steps
        or step % config.evaluation_interval == 0
        or step == config.total_steps
    )
```

Before the collection loop, evaluate step zero with the fixed seed `seeds.environment + 1_000_000`, log it, save `step-000000.pt`, and initialise `best.pt` from that result. In the loop, retain the existing stochastic action, uniform replay, termination/truncation, update, and metric semantics. At each due step, evaluate once using the same fixed seed. Save a milestone snapshot whenever the step is in `milestone_steps`, and replace `best.pt` only on strict improvement.

The CLI accepts only `--config`, loads it, runs training, and prints best checkpoint, step, mean return, and milestone count.

- [ ] **Step 4: Run training tests and direct-entry-point verification**

Run:

```bash
.venv/bin/python -m pytest tests/test_integration.py -k "evaluation_due or smoke_training" -q
.venv/bin/python scripts/sac_train.py --help
```

Expected: tests pass and help exits `0` with `--config` documented.

- [ ] **Step 5: Commit Task 2**

```bash
git add scripts/train.py scripts/sac_train.py tests/test_integration.py
git commit -m "feat: train SAC with policy milestones"
```

---

### Task 3: SAC evaluation and single/batch visualisation

**Files:**
- Delete: `scripts/evaluate.py`
- Delete: `scripts/visualise.py`
- Create: `scripts/sac_eval.py`
- Create: `scripts/sac_visualise.py`
- Modify: `tests/test_integration.py`

**Interfaces:**
- Produces: `evaluate_checkpoint(path, episodes, seed, device="cpu") -> EvaluationResult`.
- Produces: `discover_milestone_checkpoints(directory) -> tuple[tuple[int, Path], ...]`.
- Produces: `video_output_path(output_dir, checkpoint) -> Path`.
- Produces: `collect_rollout_frames(env, normalised_policy, seed) -> tuple[list[np.ndarray], float]`.

- [ ] **Step 1: Write failing evaluation and checkpoint-discovery tests**

Add:

```python
from scripts.sac_eval import evaluate_checkpoint
from scripts.sac_visualise import (
    collect_rollout_frames,
    discover_milestone_checkpoints,
    video_output_path,
)


def test_smoke_checkpoint_evaluates_for_one_complete_episode(tmp_path):
    """A milestone actor must support standalone deterministic evaluation."""
    config = _temporary_smoke_config(tmp_path)
    train(config)

    result = evaluate_checkpoint(
        config.milestone_checkpoint_dir / "step-000000.pt",
        episodes=1,
        seed=11,
    )

    assert len(result.returns) == 1
    assert np.isfinite(result.mean_return)


def test_discover_milestones_sorts_numeric_steps_and_ignores_other_files(tmp_path):
    """Batch rendering order must follow training progress, not directory order."""
    for name in ("step-100000.pt", "step-000000.pt", "step-020000.pt", "best.pt"):
        (tmp_path / name).touch()

    discovered = discover_milestone_checkpoints(tmp_path)

    assert [(step, path.name) for step, path in discovered] == [
        (0, "step-000000.pt"),
        (20_000, "step-020000.pt"),
        (100_000, "step-100000.pt"),
    ]


def test_video_output_uses_checkpoint_stem(tmp_path):
    """Every milestone must map to an unambiguous MP4 filename."""
    assert video_output_path(tmp_path, Path("step-020000.pt")) == (
        tmp_path / "step-020000.mp4"
    )
```

Also retain the lightweight two-step render environment test that asserts three frames and a return of `2.0`, with truncation ending the rollout.

- [ ] **Step 2: Run Task 3 tests and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_integration.py -k "evaluates or discover or video_output or rollout_frames" -q
```

Expected: collection fails because the renamed evaluation and visualisation modules do not exist.

- [ ] **Step 3: Implement `scripts/sac_eval.py`**

Port the deterministic evaluation boundary under the SAC-specific name. Validate positive episode count, load `LoadedPolicy`, pass its actor/environment/bounds to `evaluate_actor`, and retain CLI flags `--checkpoint`, `--episodes`, `--threshold`, `--seed`, and `--device`. Print returns, mean, and standard deviation; return `1` only when a supplied threshold is missed.

- [ ] **Step 4: Implement milestone discovery and frame collection**

In `scripts/sac_visualise.py`, implement:

```python
_MILESTONE_PATTERN = re.compile(r"^step-(\d+)\.pt$")


def discover_milestone_checkpoints(directory: str | Path):
    """Return milestone checkpoint steps and paths in numeric order."""
    source = Path(directory)
    if not source.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {source}")
    discovered = []
    seen = set()
    for path in source.iterdir():
        match = _MILESTONE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if step in seen:
            raise ValueError(f"Duplicate milestone step: {step}")
        seen.add(step)
        discovered.append((step, path))
    if not discovered:
        raise ValueError(f"No milestone checkpoints found in: {source}")
    return tuple(sorted(discovered))


def video_output_path(output_dir: str | Path, checkpoint: str | Path) -> Path:
    """Map one checkpoint filename to its MP4 output path."""
    return Path(output_dir) / f"{Path(checkpoint).stem}.mp4"
```

`collect_rollout_frames` resets with the supplied seed, records the initial frame, scales deterministic normalised actions, records a frame after every step, sums reward, and returns on `terminated or truncated`.

- [ ] **Step 5: Implement mutually exclusive single and directory CLI modes**

Use two required mutually exclusive argument groups: one for `--checkpoint` versus `--checkpoint-dir`, and one for `--output` versus `--output-dir`. After parsing, reject crossed modes (`--checkpoint` with `--output-dir`, or `--checkpoint-dir` with `--output`). Single mode renders one checkpoint. Directory mode discovers and renders every milestone sequentially. Both modes use the same `--seed`, `--fps`, and `--device`; validate positive FPS, close each environment in `finally`, create output parents, and print each output path and episode return.

- [ ] **Step 6: Run Task 3 verification and commit**

Run:

```bash
.venv/bin/python -m pytest tests/test_integration.py -q
.venv/bin/python scripts/sac_eval.py --help
.venv/bin/python scripts/sac_visualise.py --help
.venv/bin/ruff check scripts tests/test_integration.py
git diff --check
```

Expected: all commands exit `0`; no MP4 is encoded.

Commit:

```bash
git add scripts/evaluate.py scripts/visualise.py scripts/sac_eval.py \
  scripts/sac_visualise.py tests/test_integration.py
git commit -m "feat: evaluate and visualise SAC milestones"
```

---

### Task 4: Presets, dependencies, README, and inexpensive acceptance

**Files:**
- Delete: `configs/sac.yaml`
- Delete: `configs/smoke_test.yaml`
- Create: `configs/sac_half_cheetah.yaml`
- Create: `configs/sac_pendulum.yaml`
- Create: `configs/sac_smoke_test.yaml`
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Modify: `README.md`
- Verify: `src/`, `scripts/`, `tests/`, and `configs/`

**Interfaces:**
- Produces three complete SAC presets and exact local commands for the full HalfCheetah experiment.
- Adds Gymnasium `classic-control` alongside the existing `mujoco` extra.

- [ ] **Step 1: Create complete environment-specific presets**

Use the following HalfCheetah experiment values:

```yaml
env_id: HalfCheetah-v5
seed: 500336
env_kwargs: {}
cuda: false
model: {hidden_dims: [256, 256], activation: relu}
optimiser: {actor_lr: 0.0003, critic_lr: 0.0003, alpha_lr: 0.0003}
sac: {gamma: 0.99, tau: 0.005, initial_alpha: 0.2}
training:
  replay_capacity: 1000000
  batch_size: 256
  warmup_steps: 10000
  total_steps: 100000
  update_every: 1
  log_interval: 100
  milestone_steps: [0, 20000, 40000, 60000, 80000, 100000]
evaluation: {interval: 5000, episodes: 5}
artifacts:
  root: outputs/experiments/half-cheetah
```

Create a Pendulum preset with the same 100k optimisation settings used by the proven MVP and `artifacts.root: outputs/experiments/pendulum`. Create a smoke preset with 64 total steps, 8 warm-up steps, batch size 8, replay capacity 128, evaluation interval 16, one evaluation episode, milestones `[0, 32, 64]`, and `artifacts.root: outputs/experiments/pendulum-smoke`. Each loader-derived run directory appends `seed-<seed>`.

- [ ] **Step 2: Update and lock rendering dependencies**

Change:

```toml
"gymnasium[mujoco]>=1.3.0"
```

to:

```toml
"gymnasium[classic-control,mujoco]>=1.3.0"
```

Run:

```bash
uv lock
uv sync
```

Expected: `pygame-ce` is present through Gymnasium's `classic-control` extra and `uv lock --check` exits `0`.

- [ ] **Step 3: Update README dependency and runbook sections**

Document:

```markdown
| `gymnasium[classic-control,mujoco]` | Gymnasium environments, Pendulum rendering, and MuJoCo simulation/rendering |
| `pygame-ce` | RGB rendering for classic-control environments such as `Pendulum-v1` |
```

Add exact commands:

```bash
# Inexpensive wiring check
uv run python scripts/sac_train.py --config configs/sac_smoke_test.yaml

# Full HalfCheetah training — user runs locally
uv run python scripts/sac_train.py --config configs/sac_half_cheetah.yaml

# Monitor training — user runs locally
uv run tensorboard \
  --logdir outputs/experiments/half-cheetah/seed-500336/tensorboard

# Evaluate the selected policy — user runs locally
uv run python scripts/sac_eval.py \
  --checkpoint outputs/experiments/half-cheetah/seed-500336/checkpoints/best.pt \
  --episodes 5

# Encode all six milestone videos — user runs locally
uv run python scripts/sac_visualise.py \
  --checkpoint-dir outputs/experiments/half-cheetah/seed-500336/checkpoints/milestones \
  --output-dir outputs/videos/half-cheetah/seed-500336
```

State that Codex does not execute the last four expensive commands.

- [ ] **Step 4: Run complete inexpensive verification**

Run:

```bash
uv lock --check
.venv/bin/ruff format --check src tests scripts
.venv/bin/ruff check src tests scripts
.venv/bin/python -m compileall -q src scripts tests
.venv/bin/python -m pytest -q
git diff --check
.venv/bin/python scripts/sac_train.py --config configs/sac_smoke_test.yaml
```

Expected: every command exits `0`; the smoke run produces best, step-0, step-32, and step-64 checkpoints plus CSV and TensorBoard artifacts. No HalfCheetah run or video encoding occurs.

- [ ] **Step 5: Verify naming, documentation, and PR scope**

Run:

```bash
test ! -e scripts/train.py
test ! -e scripts/evaluate.py
test ! -e scripts/visualise.py
test -e scripts/sac_train.py
test -e scripts/sac_eval.py
test -e scripts/sac_visualise.py
! rg -n -i '(normalized|normalization|optimizer|optimization|behavior|visualization)' \
  README.md configs scripts src tests
git diff --name-status origin/main...HEAD
```

Expected: only SAC/replay infrastructure, SAC scripts/utilities/configuration, tests, dependencies, and documentation appear. Generated `outputs/` files remain ignored and absent from the diff.

- [ ] **Step 6: Commit Task 4**

```bash
git add configs/sac.yaml configs/smoke_test.yaml configs/sac_half_cheetah.yaml \
  configs/sac_pendulum.yaml configs/sac_smoke_test.yaml pyproject.toml uv.lock README.md
git commit -m "docs: add SAC experiment runbook"
```

## Explicitly Deferred Local Acceptance

After the branch passes automated verification, the user runs full HalfCheetah training, checks TensorBoard/evaluation, and encodes all six milestone videos. The branch is not ready to open as a PR until those local outputs have been inspected and the user confirms the run is acceptable.
