# half_cheetah_rle

RLE Group Project - Half Cheetah

## Submission artefacts

- [Final project report](report/RL_Project_Template-final.pdf)
- [Fully executed statistical analysis notebook](notebooks/RLE_GA2_statistical_analysis.ipynb)
- [Official statistical analysis outputs](analysis_outputs/)

The notebook contains the stored outputs from one complete top-to-bottom Colab
execution. It covers the 160-run factorial experiment, Stable-Baselines3
benchmarks, sample efficiency, wind response, trajectory log-separation and
final-policy reward decomposition. The output directory contains every
exported figure and reviewable result table. Its compressed archive also
preserves the two raw CSVs that exceed GitHub's per-file size limit.

The structure check verifies that every code cell was executed once in order
and that no execution errors were stored:

```bash
uv run pytest tests/test_statistical_notebook_structure.py -q
```

## Environment setup

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/) for dependency management.

From the repository root, run:

```bash
uv sync
uv run python --version
```

`uv sync` creates a project environment in `.venv` from `pyproject.toml` and `uv.lock`. Use `uv run` to run commands without activating the environment manually.

For example:

```bash
# Run evaluation pipeline demo
uv run python scripts/demo_random_agent.py

# Evaluate policy & render rollout video
uv run python scripts/evaluate.py --env HalfCheetah-v5 --episodes 10

# SAC training check
uv run python scripts/sac_train.py --config configs/sac_smoke_test.yaml

# Launch TensorBoard monitoring
uv run tensorboard --logdir logs/pipeline_demo
uv run ruff check .
```

## Training and evaluation

Three algorithms are implemented: SAC, DDPG, and TD3. Each has its own
training script and config, since their hyperparameters and update rules
genuinely differ, but evaluation and video rendering are shared —
`scripts/eval_checkpoint.py` and `scripts/visualise_checkpoint.py` work on
a checkpoint from any of the three unchanged, since checkpoint loading and
actor evaluation both dispatch on the checkpoint's own recorded algorithm
and actor type rather than assuming SAC.

| Algorithm | Train script | Default config | Artifact root |
| --- | --- | --- | --- |
| SAC | `scripts/sac_train.py` | `configs/sac_half_cheetah.yaml` | `outputs/experiments/half-cheetah` |
| DDPG | `scripts/ddpg_train.py` | `configs/ddpg_half_cheetah.yaml` | `outputs/experiments/ddpg/half-cheetah` |
| TD3 | `scripts/td3_train.py` | `configs/td3_half_cheetah.yaml` | `outputs/experiments/td3/half-cheetah` |

The artifact root is **not** a simple find-and-replace between algorithms —
DDPG and TD3 nest under their own algorithm subdirectory, SAC does not.
Any command below scoped to a directory path needs the matching root from
this table, not SAC's by default. Each run directory is further named
`{algorithm}_{replay_sampling}_{activation}_{seed}` (e.g.
`sac_uniform_relu_500336`, `td3_prioritised_tanh_500324`), so different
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

The commands below are written for SAC as the primary worked example, with
a note under each showing the TD3 equivalent. Training uses stochastic
(SAC) or exploration-noised (DDPG/TD3) actions; evaluation and videos
always use the deterministic action from the same learned policy.

Run the wiring check with:

```bash
uv run python scripts/sac_train.py --config configs/sac_smoke_test.yaml
# TD3: uv run python scripts/td3_train.py --config configs/td3_smoke_test.yaml
```

### Single run

Run the following commands locally from the repository root for one HalfCheetah run:

```bash
# Full HalfCheetah training — user runs locally
uv run python scripts/sac_train.py --config configs/sac_half_cheetah.yaml

# Monitor training — user runs locally
uv run tensorboard \
  --logdir outputs/experiments/half-cheetah/sac_uniform_relu_500336/tensorboard

# Evaluate the selected policy — user runs locally
uv run python scripts/eval_checkpoint.py \
  --checkpoint outputs/experiments/half-cheetah/sac_uniform_relu_500336/checkpoints/best.pt \
  --episodes 5

# Encode all six milestone videos — user runs locally
uv run python scripts/visualise_checkpoint.py \
  --checkpoint-dir outputs/experiments/half-cheetah/sac_uniform_relu_500336/checkpoints/milestones \
  --output-dir outputs/videos/half-cheetah/sac_uniform_relu_500336
```

**Running TD3 instead**: swap `sac_train.py` for `td3_train.py`, the config
for `configs/td3_half_cheetah.yaml`, and the artifact path for
`outputs/experiments/td3/half-cheetah/td3_uniform_relu_500336`. The eval and
visualise commands are otherwise identical — same scripts, just a different
`--checkpoint`/`--checkpoint-dir` path.

### Full ten-seed sweep

`--seed` overrides the YAML's seed on any SAC entry point. The commands below
iterate the ten canonical run seeds in `EXPERIMENT_SEEDS`
(`src/utils/seeding.py`) rather than retyping them, so the seed list can
never drift out of sync between train, evaluate, and visualise:

```bash
# Train every experiment seed — user runs locally (long-running)
for seed in $(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)"); do
  uv run python scripts/sac_train.py --config configs/sac_half_cheetah.yaml --seed $seed
done

# Monitor every seed together, overlaid in one TensorBoard view — user runs locally
uv run tensorboard --logdir outputs/experiments/half-cheetah

# Evaluate the selected policy for every seed — user runs locally
for seed in $(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)"); do
  uv run python scripts/eval_checkpoint.py \
    --checkpoint outputs/experiments/half-cheetah/sac_uniform_relu_$seed/checkpoints/best.pt \
    --episodes 5
done

# Encode milestone videos for every seed — user runs locally
for seed in $(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)"); do
  uv run python scripts/visualise_checkpoint.py \
    --checkpoint-dir outputs/experiments/half-cheetah/sac_uniform_relu_$seed/checkpoints/milestones \
    --output-dir outputs/videos/half-cheetah/sac_uniform_relu_$seed
done
```

**Running TD3 instead**: replace `scripts/sac_train.py`/`configs/sac_half_cheetah.yaml`
with `scripts/td3_train.py`/`configs/td3_half_cheetah.yaml`, and every
`outputs/experiments/half-cheetah/sac_uniform_relu_$seed` path with
`outputs/experiments/td3/half-cheetah/td3_uniform_relu_$seed`. The seed list,
eval, and visualise commands need no other changes.

The milestone directory contains deterministic actor snapshots from steps 0,
20,000, 40,000, 60,000, 80,000, and 100,000. The visualiser gives every
checkpoint the same environment seed, making policy progress easier to compare.

### Full factorial sweep

`--activation` and `--replay-sampling` override the YAML the same way
`--seed` does. The commands below cover the complete SAC grid — every
activation (`relu`, `silu`, `hardtanh`, `tanh`) times both replay strategies
(`uniform`, `prioritised`) times all ten `EXPERIMENT_SEEDS` — 80 runs in
total. DDPG and TD3 expose the identical `--activation`/`--replay-sampling`
overrides, so the same grid shape applies to all three algorithms. The
sweep is safe to interrupt and re-run: a config whose run already
reached its final evaluation step is detected and skipped rather than
retrained (see `run_already_completed` in `src/utils/metrics.py`), so
restarting the same loop after an interruption only trains what's missing.

```bash
# Train the full grid — user runs locally (long-running; safe to interrupt/resume)
for activation in relu silu hardtanh tanh; do
  for replay_sampling in uniform prioritised; do
    for seed in $(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)"); do
      uv run python scripts/sac_train.py \
        --config configs/sac_half_cheetah.yaml \
        --activation $activation \
        --replay-sampling $replay_sampling \
        --seed $seed
    done
  done
done

# Monitor every arm together, overlaid in one TensorBoard view — user runs locally
uv run tensorboard --logdir outputs/experiments/half-cheetah

# Evaluate the selected policy for every arm — user runs locally
for activation in relu silu hardtanh tanh; do
  for replay_sampling in uniform prioritised; do
    for seed in $(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)"); do
      uv run python scripts/eval_checkpoint.py \
        --checkpoint "outputs/experiments/half-cheetah/sac_${replay_sampling}_${activation}_${seed}/checkpoints/best.pt" \
        --episodes 5
    done
  done
done

# Encode milestone videos for every arm — user runs locally
# (480 videos total across the full grid; consider running this per-arm
# rather than all at once unless you actually need every combination.)
for activation in relu silu hardtanh tanh; do
  for replay_sampling in uniform prioritised; do
    for seed in $(uv run python -c "from src.utils.seeding import EXPERIMENT_SEEDS; print(*EXPERIMENT_SEEDS)"); do
      uv run python scripts/visualise_checkpoint.py \
        --checkpoint-dir "outputs/experiments/half-cheetah/sac_${replay_sampling}_${activation}_${seed}/checkpoints/milestones" \
        --output-dir "outputs/videos/half-cheetah/sac_${replay_sampling}_${activation}_${seed}"
    done
  done
done
```

**Running TD3 instead**: the loop structure, activation list, and replay
strategies are identical. Replace `sac_train.py` with `td3_train.py`,
`configs/sac_half_cheetah.yaml` with `configs/td3_half_cheetah.yaml`, and
every `outputs/experiments/half-cheetah/sac_...` path with
`outputs/experiments/td3/half-cheetah/td3_...` (note the extra `td3/`
path segment — see the artifact-root table above).

### SAC hyperparameter provenance

TD3 and DDPG do not yet have an equivalent verified provenance table below
— their hyperparameters exist in `configs/td3_half_cheetah.yaml` and
`configs/ddpg_half_cheetah.yaml`, but tracing each setting to its source
paper (Fujimoto, van Hoof, and Meger (2018) for TD3; Lillicrap et al.
(2016) for DDPG) the way this section does for SAC has not been done —
worth adding before either is cited in the report with the same rigor
SAC's settings currently have.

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

References:

- Haarnoja, Zhou, Abbeel, and Levine (2018a), [*Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*](https://arxiv.org/abs/1801.01290), arXiv:1801.01290. The exact shared settings are listed in the [supplementary hyperparameter table](https://proceedings.mlr.press/v80/haarnoja18b/haarnoja18b-supp.pdf).
- Haarnoja et al. (2018b), [*Soft Actor-Critic Algorithms and Applications*](https://arxiv.org/abs/1812.05905), arXiv:1812.05905.

## Stable-Baselines3 comparison

SAC and TD3 each have a matched SB3 baseline, trained on the same config
file's hyperparameters, to check our implementations against widely-used
reference implementations. DDPG is not part of the current baseline sweep.
The SB3 entry points use algorithm-prefixed names: `sac_train.py`,
`sac_eval.py`, `sac_visualise.py`, and `sac_config.py` for SAC, with the
corresponding `td3_*` files for TD3.
SB3 baselines write to a sibling of the custom implementation's artifact root
with `-sb3` appended (e.g. SAC's `outputs/experiments/half-cheetah` becomes
`outputs/experiments/half-cheetah-sb3`; TD3's
`outputs/experiments/td3/half-cheetah` becomes
`outputs/experiments/td3/half-cheetah-sb3`), and are tagged
`sb3-sac`/`sb3-td3` in their run directory names, so they never collide with
the custom runs.

```bash
# SAC SB3 baseline, one seed — user runs locally
uv run python baselines/sb3/sac_train.py --config configs/sac_half_cheetah.yaml

# TD3 SB3 baseline, one seed — user runs locally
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

A DDPG SB3 baseline does not exist yet.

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
`artifacts.root`, not a hardcoded guess, so they stay correct if a config's
artifact root changes.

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

The final statistical notebook reads these precomputed tables from Google
Drive rather than loading policies or requiring repository credentials in
Colab.

To activate the environment manually:

```bash
# macOS and Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

## Available packages

Running `uv sync` installs the following project dependencies automatically.

### Core reinforcement learning

| Package | Purpose |
| --- | --- |
| `torch` | Tensors, neural networks, probability distributions, automatic differentiation, and optimisers |
| `gymnasium[classic-control,mujoco]` | Gymnasium environments, Pendulum rendering, and MuJoCo simulation and rendering |
| `pygame-ce` | RGB rendering for classic-control environments such as `Pendulum-v1` |
| `numpy` | Numerical arrays, observations, actions, replay data, and analysis |
| `pyyaml` | Loading YAML experiment configuration |
| `stable-baselines3` | Reference SAC/TD3 baselines under `baselines/sb3/`, trained on matched hyperparameters for comparison against this project's own implementations |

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

`tqdm` is not installed initially.

## Editor setup

All editors should use the Python interpreter created inside `.venv`:

```text
macOS/Linux: <repository>/.venv/bin/python
Windows:     <repository>/.venv/Scripts/python.exe
```

### PyCharm

Open the repository folder and select the existing uv environment. If it is not detected automatically, open the Python interpreter settings and select the interpreter inside `.venv`.

### Visual Studio Code

Install the Microsoft Python extension, open the repository folder, then use the status-bar environment selector or run **Python: Select Interpreter** from the Command Palette. Select the interpreter inside `.venv`.

### Spyder

Open **Preferences > Python interpreter**, select the interpreter inside `.venv`, and restart the IPython kernel. Spyder may ask for a compatible `spyder-kernels` package in the selected environment; if so, add the requested version with uv.

### Other editors

Select the interpreter inside `.venv`, or run commands from the editor's terminal with `uv run`.

## Managing dependencies

Add a runtime dependency with:

```bash
uv add <package>
```

Add a development dependency with:

```bash
uv add --dev <package>
```

Commit both `pyproject.toml` and `uv.lock` after an agreed dependency change.
