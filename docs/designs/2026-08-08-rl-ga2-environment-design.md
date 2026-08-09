# RL GA2 Environment Design

**Date:** 8 August 2026

**Repository:** `Ebunona1/half_cheetah_rle`
**Scope:** A reproducible Python environment and general-purpose starting dependency set for the RL GA2 project.

## Context

Israel started the shared repository with a barebones project structure. The group subsequently agreed in WhatsApp to use uv for dependency management, and JB volunteered to set up the uv project environment.

## Goals

1. Standardise the repository on Python 3.12 and uv.
2. Give contributors a reproducible environment across their local or remote machines.
3. Provide the packages needed for PyTorch reinforcement learning, Gymnasium/MuJoCo environments, configuration, testing, metrics, plots, TensorBoard, and videos.
4. Keep the environment usable from different editors and IDEs.
5. Document a short setup path that can be added to the project README.

## Environment and dependency design

### Python and uv

- Standardise on Python `>=3.12,<3.13`.
- Commit `.python-version` with `3.12`.
- Use uv to create a project-local `.venv`.
- Declare direct dependencies in `pyproject.toml`.
- Commit `uv.lock` so contributors resolve the same package versions.
- Keep `.venv` ignored by Git.
- Use `uv sync` as the single environment-creation command after cloning.

The lockfile is committed; the `.venv` directory is not. Each contributor creates their own environment from the same project definition and lockfile.

### Core dependencies

| Dependency | Purpose |
| --- | --- |
| `torch` | Tensors, neural networks, distributions, automatic differentiation, and optimisers |
| `gymnasium[mujoco]` | Gymnasium, MuJoCo, `Pendulum-v1`, and `HalfCheetah-v5` |
| `numpy` | Numerical arrays, observations, actions, replay data, and analysis |
| `pyyaml` | Loading YAML experiment configuration |

### Monitoring, analysis, and visualisation dependencies

| Dependency | Purpose |
| --- | --- |
| `tensorboard` | Live metrics, loss curves, Q-values, action statistics, and run comparison |
| `matplotlib` | Learning curves, diagnostic panels, and report figures |
| `pandas` | Reading, aggregating, and comparing experiment metrics |
| `imageio` | Writing rendered rollout frames |
| `imageio-ffmpeg` | Encoding rollout videos |

`tqdm` is not included because periodic terminal summaries and TensorBoard provide the required progress feedback.

### Development dependencies

| Dependency | Purpose |
| --- | --- |
| `pytest` | Automated testing |
| `pytest-cov` | Test coverage reporting |
| `ruff` | Formatting and linting |

Development packages will be declared in a uv development dependency group.

## Possible future dependencies

| Dependency | Possible use |
| --- | --- |
| `stable-baselines3` | External performance baseline |

Contributors can extend this list as new requirements emerge.

## Repository changes

The uv setup adds or updates only the following project-level files:

```text
half_cheetah_rle/
├── .python-version       # new: selects Python 3.12
├── pyproject.toml        # new: project metadata and direct dependencies
├── uv.lock               # new: exact resolved dependency graph
├── README.md             # updated: shared setup and verification commands
└── .gitignore            # existing: already excludes .venv and generated outputs
```

The existing `configs`, `scripts`, and `src` contents remain unchanged by the environment setup.

## Shared setup workflow

From the repository root:

```bash
uv sync
uv run python --version
```

`uv sync` creates or updates the project-local `.venv` from `pyproject.toml` and `uv.lock`. Contributors can run project commands with `uv run ...` without manually activating the environment.

If manual activation is preferred:

```bash
# macOS and Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

The interpreter paths are:

```text
macOS/Linux: <repository>/.venv/bin/python
Windows:     <repository>/.venv/Scripts/python.exe
```

## Editor and IDE workflows

Every editor uses the same uv-created `.venv`. Editor configuration is local and does not replace `uv sync` or change the dependency files.

### PyCharm

1. Run `uv sync` from the repository root.
2. Open the repository folder in PyCharm.
3. If the environment is not selected automatically, open the Python interpreter settings.
4. Add or select the existing uv environment at `.venv/bin/python` on macOS/Linux or `.venv\Scripts\python.exe` on Windows.

PyCharm supports selecting an existing uv environment directly.

### Visual Studio Code

1. Install the Microsoft Python extension and open the repository folder.
2. Run `uv sync` in the integrated terminal.
3. Use the status-bar environment selector or run **Python: Select Interpreter** from the Command Palette.
4. Select the interpreter inside `.venv` if VS Code has not discovered it automatically.

VS Code searches workspace folders for `.venv` environments and uses the selected interpreter for running, debugging, completion, and testing.

### Spyder

1. Run `uv sync` from a system terminal.
2. Open Spyder's **Preferences > Python interpreter** settings.
3. Select the Python interpreter inside the repository's `.venv`.
4. Restart the IPython kernel after changing the interpreter.

Spyder may request a compatible `spyder-kernels` package in the selected environment. If so, it can be added with uv.

### Other editors and terminal workflows

Any editor can use the same `.venv` interpreter path. Editor-independent commands should use `uv run`, for example:

```bash
uv run python scripts/train.py
uv run pytest
uv run ruff check .
```

## Expected outcome

After the environment work is implemented, a contributor should be able to clone the repository, install uv, run `uv sync`, select the generated `.venv` in their preferred editor, and access the same locked Python 3.12 dependencies as the rest of the group.
