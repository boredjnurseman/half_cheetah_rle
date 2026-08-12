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
uv run python scripts/train.py --config configs/smoke_test.yaml
uv run tensorboard --logdir logs/tensorboard
uv run ruff check .
```

## Pendulum SAC MVP

The MVP trains Soft Actor-Critic on `Pendulum-v1` with uniform replay. The
smoke preset is a short wiring check; it does not demonstrate learning:

```bash
uv run python scripts/train.py --config configs/smoke_test.yaml
```

Codex does not run the following four expensive commands. Run them locally
from the repository root when you are ready to train and assess the full MVP:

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

Training writes long-form CSV and TensorBoard metrics and retains only the
actor checkpoint with the best periodic deterministic evaluation return.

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
