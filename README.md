# half_cheetah_rle

RLE Group Project - Half Cheetah

## Submission artefacts

- [Final project report](report/RL_Project_Template-final.pdf)
- [Fully executed statistical analysis notebook](data_analysis/RLE_GA2_statistical_analysis.ipynb)
- [Official statistical analysis outputs](data_analysis/data_analysis_outputs/)

The notebook contains the stored outputs from one complete top-to-bottom Colab
execution. It covers the 160-run factorial experiment, Stable-Baselines3
benchmarks, sample efficiency, wind response, trajectory log-separation and
final-policy reward decomposition. The output directory contains every
exported figure and reviewable result table.

## Environment setup

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/) for dependency management.

From the repository root, run:

```bash
uv sync
uv run python --version
```

`uv sync` creates a project environment in `.venv` from `pyproject.toml` and `uv.lock`. Use `uv run` to run commands without activating the environment manually.

Sanity-check the environment:

```bash
# Evaluation-pipeline smoke test: environment, wrapper, logging, checkpointing, video
uv run python scripts/smoke_test/demo_random_agent.py

# Evaluate a random policy
uv run python scripts/smoke_test/smoke_eval.py --env HalfCheetah-v5 --episodes 10

# Render a random policy's rollout to video
uv run python scripts/smoke_test/smoke_visualise.py --env HalfCheetah-v5

# Launch TensorBoard monitoring
uv run tensorboard --logdir logs/pipeline_demo

# Run the linter
uv run ruff check .
```

### Available packages

Running `uv sync` installs the following project dependencies automatically.

#### Core reinforcement learning

| Package | Purpose |
| --- | --- |
| `torch` | Tensors, neural networks, probability distributions, automatic differentiation, and optimisers |
| `gymnasium[classic-control,mujoco]` | Gymnasium environments, Pendulum rendering, and MuJoCo simulation and rendering |
| `pygame-ce` | RGB rendering for classic-control environments such as `Pendulum-v1` |
| `numpy` | Numerical arrays, observations, actions, replay data, and analysis |
| `pyyaml` | Loading YAML experiment configuration |
| `stable-baselines3` | Reference SAC/TD3 baselines under `baselines/sb3/`, trained on matched hyperparameters for comparison against this project's own implementations |

#### Monitoring and visualisation

| Package | Purpose |
| --- | --- |
| `tensorboard` | Live metrics, loss curves, Q-values, action statistics, and run comparison |
| `matplotlib` | Learning curves, diagnostic panels, and report figures |
| `pandas` | Reading, aggregating, and comparing experiment metrics |
| `imageio` | Writing rendered rollout frames |
| `imageio-ffmpeg` | Encoding rollout videos |

#### Development

| Package | Purpose |
| --- | --- |
| `pytest` | Automated testing |
| `pytest-cov` | Test coverage reporting |
| `ruff` | Formatting and linting |

### Editor setup

All editors should use the Python interpreter created inside `.venv`:

```text
macOS/Linux: <repository>/.venv/bin/python
Windows:     <repository>/.venv/Scripts/python.exe
```

#### PyCharm

Open the repository folder and select the existing uv environment. If it is not detected automatically, open the Python interpreter settings and select the interpreter inside `.venv`.

#### Visual Studio Code

Install the Microsoft Python extension, open the repository folder, then use the status-bar environment selector or run **Python: Select Interpreter** from the Command Palette. Select the interpreter inside `.venv`.

#### Spyder

Open **Preferences > Python interpreter**, select the interpreter inside `.venv`, and restart the IPython kernel. Spyder may ask for a compatible `spyder-kernels` package in the selected environment; if so, add the requested version with uv.

#### Other editors

Select the interpreter inside `.venv`, or run commands from the editor's terminal with `uv run`.

### Managing dependencies

Add a runtime dependency with:

```bash
uv add <package>
```

Add a development dependency with:

```bash
uv add --dev <package>
```

Commit both `pyproject.toml` and `uv.lock` after an agreed dependency change.

## Training and evaluation

Two algorithms are implemented: SAC and TD3. Each has its own
training script and config, since their hyperparameters and update rules
genuinely differ, but evaluation and video rendering are shared —
`scripts/eval_checkpoint.py` and `scripts/visualise_checkpoint.py` work on
a checkpoint from either unchanged, since checkpoint loading and
actor evaluation both dispatch on the checkpoint's own recorded algorithm
and actor type rather than assuming SAC.

| Algorithm | Train script | Default config | Artifact root |
| --- | --- | --- | --- |
| SAC | `scripts/sac_train.py` | `configs/sac_half_cheetah.yaml` | `outputs/experiments/half-cheetah` |
| TD3 | `scripts/td3_train.py` | `configs/td3_half_cheetah.yaml` | `outputs/experiments/td3/half-cheetah` |

The artifact root is **not** a simple find-and-replace between algorithms —
TD3 nests under its own algorithm subdirectory, SAC does not. Each run
directory is further named `{algorithm}_{replay_sampling}_{activation}_{seed}`
(e.g. `sac_uniform_relu_500336`, `td3_prioritised_tanh_500324`), so different
algorithms, replay strategies, activations, and seeds all write to distinct
artifact directories and never silently overwrite each other. Every
training run — including SB3 baselines below — also logs a
`compute/cumulative_flops` metric alongside `evaluation/mean_return`,
viewable in the same TensorBoard session: a machine- and
wall-clock-independent measure of training cost, computed analytically
from network architecture and each algorithm's update schedule (see
`src/utils/compute_cost.py`) rather than measured from elapsed time, so it
is unaffected by which machine a run executed on or by other processes
competing for the same CPU.

Two separate runs of the same config and seed produce identical checkpoints
and metrics CSVs on the same machine — verified directly, not assumed. The
codebase does not enable `torch.use_deterministic_algorithms(True)` (see
`src/utils/seeding.py`), so exact reproduction on different hardware or BLAS
backends isn't guaranteed. This shouldn't affect the report's conclusions,
which rest on statistical comparisons across ten seeds rather than any
single run's exact numbers.

The single-run and seed-sweep commands below are written once and driven by
an `ALGORITHM` variable, so the same steps reproduce either algorithm without
editing anything — set it once per shell session and every command below
picks it up:

```bash
ALGORITHM=sac   # or: ALGORITHM=td3
CONFIG="configs/${ALGORITHM}_half_cheetah.yaml"
ROOT="outputs/experiments/half-cheetah"
[ "$ALGORITHM" = "td3" ] && ROOT="outputs/experiments/td3/half-cheetah"
```

Run the wiring check with:

```bash
uv run python scripts/${ALGORITHM}_train.py --config "configs/${ALGORITHM}_smoke_test.yaml"
```

### Single run

```bash
# Full HalfCheetah training
uv run python scripts/${ALGORITHM}_train.py --config "$CONFIG"

# Monitor training
uv run tensorboard --logdir "$ROOT/${ALGORITHM}_uniform_relu_500336/tensorboard"

# Evaluate the selected policy
uv run python scripts/eval_checkpoint.py \
  --checkpoint "$ROOT/${ALGORITHM}_uniform_relu_500336/checkpoints/best.pt" \
  --episodes 5

# Encode all six milestone videos
uv run python scripts/visualise_checkpoint.py \
  --checkpoint-dir "$ROOT/${ALGORITHM}_uniform_relu_500336/checkpoints/milestones" \
  --output-dir "outputs/videos/half-cheetah/${ALGORITHM}_uniform_relu_500336"
```

### Full ten-seed sweep

`--seed` overrides the YAML's seed on any entry point. The commands below
iterate the ten canonical run seeds in `EXPERIMENT_SEEDS`
(`src/utils/seeding.py`) rather than retyping them, so the seed list can
never drift out of sync between train, evaluate, and visualise:

```bash
SEEDS=$(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)")

# Train every experiment seed (long-running)
for seed in $SEEDS; do
  uv run python scripts/${ALGORITHM}_train.py --config "$CONFIG" --seed "$seed"
done

# Monitor every seed together, overlaid in one TensorBoard view
uv run tensorboard --logdir "$ROOT"

# Evaluate the selected policy for every seed
for seed in $SEEDS; do
  uv run python scripts/eval_checkpoint.py \
    --checkpoint "$ROOT/${ALGORITHM}_uniform_relu_${seed}/checkpoints/best.pt" \
    --episodes 5
done

# Encode milestone videos for every seed
for seed in $SEEDS; do
  uv run python scripts/visualise_checkpoint.py \
    --checkpoint-dir "$ROOT/${ALGORITHM}_uniform_relu_${seed}/checkpoints/milestones" \
    --output-dir "outputs/videos/half-cheetah/${ALGORITHM}_uniform_relu_${seed}"
done
```

The milestone directory contains deterministic actor snapshots from steps 0,
20,000, 40,000, 60,000, 80,000, and 100,000. The visualiser gives every
checkpoint the same environment seed, making policy progress easier to compare.

### Full factorial sweep

`--activation` and `--replay-sampling` override the YAML the same way
`--seed` does. The full factorial sweep is 2 algorithms × 4 activations
(`relu`, `silu`, `hardtanh`, `tanh`) × 2 replay strategies
(`uniform`, `prioritised`) × 10 `EXPERIMENT_SEEDS` = 160 runs. The sweep is
safe to interrupt and re-run: a config whose run already reached its final
evaluation step is detected and skipped rather than retrained (see
`run_already_completed` in `src/utils/log_metrics.py`), so restarting the same
loop after an interruption only trains what's missing.

```bash
SEEDS=$(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)")

# Train the full 160-run grid (long-running; safe to interrupt/resume)
for algorithm in sac td3; do
  for activation in relu silu hardtanh tanh; do
    for replay_sampling in uniform prioritised; do
      for seed in $SEEDS; do
        uv run python scripts/${algorithm}_train.py \
          --config "configs/${algorithm}_half_cheetah.yaml" \
          --activation "$activation" \
          --replay-sampling "$replay_sampling" \
          --seed "$seed"
      done
    done
  done
done

# Monitor every algorithm and arm together, overlaid in one TensorBoard view
uv run tensorboard --logdir outputs/experiments

# Evaluate the selected policy for every arm
for algorithm in sac td3; do
  root="outputs/experiments/half-cheetah"
  [ "$algorithm" = "td3" ] && root="outputs/experiments/td3/half-cheetah"
  for activation in relu silu hardtanh tanh; do
    for replay_sampling in uniform prioritised; do
      for seed in $SEEDS; do
        uv run python scripts/eval_checkpoint.py \
          --checkpoint "${root}/${algorithm}_${replay_sampling}_${activation}_${seed}/checkpoints/best.pt" \
          --episodes 5
      done
    done
  done
done

# Encode milestone videos for every arm
# (960 videos total across the full grid; consider running this per-arm
# rather than all at once unless you actually need every combination.)
for algorithm in sac td3; do
  root="outputs/experiments/half-cheetah"
  [ "$algorithm" = "td3" ] && root="outputs/experiments/td3/half-cheetah"
  for activation in relu silu hardtanh tanh; do
    for replay_sampling in uniform prioritised; do
      for seed in $SEEDS; do
        uv run python scripts/visualise_checkpoint.py \
          --checkpoint-dir "${root}/${algorithm}_${replay_sampling}_${activation}_${seed}/checkpoints/milestones" \
          --output-dir "outputs/videos/half-cheetah/${algorithm}_${replay_sampling}_${activation}_${seed}"
      done
    done
  done
done
```

## Stable-Baselines3 comparison

SAC and TD3 each have a matched SB3 baseline, trained on the same config
file's hyperparameters, to check our implementations against widely-used
reference implementations. The SB3 entry points use algorithm-prefixed
names: `sac_train.py`, `sac_eval.py`, `sac_visualise.py`, and
`sac_config.py` for SAC, with the corresponding `td3_*` files for TD3.
SB3 baselines write to a sibling of the custom implementation's artifact root
with `-sb3` appended (e.g. SAC's `outputs/experiments/half-cheetah` becomes
`outputs/experiments/half-cheetah-sb3`; TD3's
`outputs/experiments/td3/half-cheetah` becomes
`outputs/experiments/td3/half-cheetah-sb3`), and are tagged
`sb3-sac`/`sb3-td3` in their run directory names, so they never collide with
the custom runs.

```bash
# SAC SB3 baseline, one seed
uv run python baselines/sb3/sac_train.py --config configs/sac_half_cheetah.yaml

# TD3 SB3 baseline, one seed
uv run python baselines/sb3/td3_train.py --config configs/td3_half_cheetah.yaml
```

Both accept the `--seed` and `--activation` overrides used by the custom
training scripts. They also expose `--replay-sampling` for CLI consistency,
but the SB3 adapters support `uniform` replay only; passing
`--replay-sampling prioritised` raises a validation error. Therefore the
ten-seed uniform/relu baseline sweep applies unchanged, while prioritised
replay remains a custom-agent experiment rather than an SB3 comparison arm.

Use the `-sb3` artifact root for TensorBoard. SB3 checkpoints are `.zip`
files and should be evaluated with the matching baseline evaluator:
`baselines/sb3/sac_eval.py` for SAC or `baselines/sb3/td3_eval.py` for TD3. The
shared `scripts/eval_checkpoint.py` loader is for this project's own `.pt`
checkpoints.

`baselines/sb3/compare_baselines.py` computes a paired difference (custom
minus SB3) across the ten canonical seeds at every milestone checkpoint,
with 95% confidence intervals, and exports both a Markdown table and a CSV:

```bash
uv run python baselines/sb3/compare_baselines.py --algorithm SAC
uv run python baselines/sb3/compare_baselines.py --algorithm TD3
```

### Monitoring a long sweep

`scripts/check_progress.py` reports how many runs are complete, actively
training, stalled, or not yet started for every algorithm and SB3 baseline
in one table, instead of counting curves in TensorBoard by eye:

```bash
uv run python scripts/check_progress.py
```

`scripts/backfill_compute_flops.py` fills in the `compute/cumulative_flops`
metric for runs that finished training before that tracking existed (or
before it was wired into a particular script) — the value is a
deterministic function of algorithm, architecture, and step count, so
already-finished runs can get it without retraining:

```bash
uv run python scripts/backfill_compute_flops.py
```

Both scripts derive every path they scan from the relevant config's own
`artifacts.root`, so they stay correct if a config's artifact root changes.

### Final-policy reward decomposition

`scripts/reward_decomposition.py` re-evaluates the 100,000-step SAC and TD3
checkpoints, verifies each reconstructed return against the logged final
return, and exports episode-, run-, seed- and algorithm-level summaries plus
the report figure. With all checkpoint folders below `outputs/experiments`, run:

```bash
uv run python scripts/reward_decomposition.py \
  --experiments-root outputs/experiments \
  --output-dir outputs/reward_decomposition
```

To activate the environment manually:

```bash
# macOS and Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

## Hyperparameter provenance

Every setting below traces to either the algorithm's source paper or an
explicit project choice, so a value in `configs/sac_half_cheetah.yaml` or
`configs/td3_half_cheetah.yaml` can always be checked against where it came
from. Both tables are also reproduced in the report; they are kept here too
since this is the document a marker actually runs commands from, and cross-
checking a setting shouldn't require switching to the PDF.

### SAC

The HalfCheetah preset uses the common SAC settings reported by Haarnoja et al.
(2018a). The implementation also uses the later automatic entropy-temperature
formulation from Haarnoja et al. (2018b). Settings introduced for this project
are identified separately below.

| Setting | Value | Provenance |
| --- | --- | --- |
| Optimiser | Adam | Haarnoja et al. (2018a), supplementary Table 1 |
| Actor and critic learning rates | `3e-4` | Haarnoja et al. (2018a), supplementary Table 1 |
| Discount, γ | `0.99` | Haarnoja et al. (2018a), supplementary Table 1 |
| Replay capacity | `1,000,000` | Haarnoja et al. (2018a), supplementary Table 1 |
| Replay sampling | Uniform | Project addition; prioritised replay is also available (`replay_sampling: "prioritised"`), using full-correction (β=1) importance-sampling weights |
| Hidden architecture | Two layers of 256 units | Haarnoja et al. (2018a), supplementary Table 1 |
| Activation | ReLU | Haarnoja et al. (2018a), supplementary Table 1 |
| Batch size | `256` | Haarnoja et al. (2018a), supplementary Table 1 |
| Polyak coefficient, τ | `0.005` | Haarnoja et al. (2018a), supplementary Table 1 |
| Target-update interval | Every step | Haarnoja et al. (2018a), supplementary Table 1 |
| Gradient updates | One per environment step after warm-up | Haarnoja et al. (2018a) for update frequency; project choice for warm-up |
| Entropy temperature | Learned automatically with target entropy `-action_dim` | Automatic-temperature formulation from Haarnoja et al. (2018b) |
| Temperature learning rate | `3e-4` | Project choice matching the actor and critic learning rate |
| Initial temperature, α | `0.2` | Project initialisation choice; α is subsequently learned |
| Environment | `HalfCheetah-v5` | Project choice using the current Gymnasium environment; the 2018 paper evaluated `HalfCheetah-v1` |
| Random seed | `500336` | Project experiment seed |
| Compute device | CPU (`cuda: false`) | Project runtime choice for the local Mac |
| Replay warm-up | `10,000` steps | Project experiment choice |
| Training budget | `100,000` environment steps | Project MVP compute budget, not the paper's training horizon |
| Logging | Every 100 steps | Project monitoring choice |
| Evaluation | Five episodes every 5,000 steps | Project evaluation choice |
| Policy milestones | 0, 20k, 40k, 60k, 80k, and 100k | Project comparison-video schedule |
| Artifact root | `outputs/experiments/half-cheetah` | Project output-layout choice |

### TD3

The HalfCheetah preset uses the common TD3 settings reported by Fujimoto,
van Hoof, and Meger (2018). The learning rate, hidden architecture, and
batch size deliberately deviate from the paper to match SAC's settings, so
the two algorithms are compared under matched network capacity and
optimisation rather than each under its own paper's original recipe.

| Setting | Value | Provenance |
| --- | --- | --- |
| Optimiser | Adam | Fujimoto, van Hoof, and Meger (2018) |
| Actor and critic learning rates | `3e-4` | Project choice, matched to SAC's learning rate for a fair cross-algorithm comparison (Fujimoto, van Hoof, and Meger (2018) use `1e-3`) |
| Discount, γ | `0.99` | Fujimoto, van Hoof, and Meger (2018) |
| Replay capacity | `1,000,000` | Fujimoto, van Hoof, and Meger (2018) |
| Replay sampling | Uniform | Project addition; prioritised replay is also available (`replay_sampling: "prioritised"`) |
| Hidden architecture | Two layers of 256 units | Project choice, matched to SAC's architecture for a fair cross-algorithm comparison (Fujimoto, van Hoof, and Meger (2018) use 400/300 units) |
| Activation | ReLU | Project choice (varied experimentally); matches the ReLU baseline used in Fujimoto, van Hoof, and Meger (2018) |
| Batch size | `256` | Project choice, matched to SAC's batch size (Fujimoto, van Hoof, and Meger (2018) use `100`) |
| Polyak coefficient, τ | `0.005` | Fujimoto, van Hoof, and Meger (2018) |
| Target-policy smoothing noise, σ | `0.2` | Fujimoto, van Hoof, and Meger (2018) |
| Target-policy noise clip, c | `0.5` | Fujimoto, van Hoof, and Meger (2018) |
| Exploration noise, σ_action | `0.1` | Fujimoto, van Hoof, and Meger (2018) |
| Policy and target-update delay, d | `2` | Fujimoto, van Hoof, and Meger (2018) |
| Critic loss | MSE | Fujimoto, van Hoof, and Meger (2018) |
| Random seed | `500336` | Project experiment seed |
| Compute device | CPU (`cuda: false`) | Project runtime choice for the local Mac |
| Replay warm-up | `10,000` steps | Fujimoto, van Hoof, and Meger (2018) (initial uniform-random exploration before policy-driven action selection) |
| Training budget | `100,000` environment steps | Project MVP compute budget, not the paper's training horizon |
| Logging | Every 100 steps | Project monitoring choice |
| Evaluation | Five episodes every 5,000 steps | Project evaluation choice, matched to SAC |
| Policy milestones | 0, 20k, 40k, 60k, 80k, and 100k | Project comparison-video schedule |
| Artifact root | `outputs/experiments/td3/half-cheetah` | Project output-layout choice |

### References

- Haarnoja, Zhou, Abbeel, and Levine (2018a), [*Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*](https://arxiv.org/abs/1801.01290), arXiv:1801.01290. The exact shared settings are listed in the [supplementary hyperparameter table](https://proceedings.mlr.press/v80/haarnoja18b/haarnoja18b-supp.pdf).
- Haarnoja et al. (2018b), [*Soft Actor-Critic Algorithms and Applications*](https://arxiv.org/abs/1812.05905), arXiv:1812.05905.
- Fujimoto, van Hoof, and Meger (2018), [*Addressing Function Approximation Error in Actor-Critic Methods*](https://arxiv.org/abs/1802.09477), arXiv:1802.09477.
