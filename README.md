# half_cheetah_rle

RLE Group Project - Half Cheetah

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
uv run python scripts/sac_train.py --config configs/sac_smoke_test.yaml
uv run ruff check .
```

## SAC experiments

The SAC scripts are environment-agnostic: YAML presets select Pendulum or
HalfCheetah, hyperparameters, evaluation schedules, milestones, and artifact
roots. Training uses stochastic actions; evaluation and videos use the
deterministic `tanh(mu)` action from the same learned stochastic policy.

Run the wiring check with:

```bash
uv run python scripts/sac_train.py --config configs/sac_smoke_test.yaml
```

Run the following commands locally from the repository root for the full HalfCheetah experiment:

```bash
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

The milestone directory contains deterministic actor snapshots from steps 0,
20,000, 40,000, 60,000, 80,000, and 100,000. The visualiser gives every
checkpoint the same environment seed, making policy progress easier to compare.
The seed is derived into every artifact directory from the YAML `seed` value,
so different runs cannot silently overwrite each other.

### SAC hyperparameter provenance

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
