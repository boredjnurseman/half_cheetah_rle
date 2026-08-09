# RL GA2 Project Scaffold Design

**Date:** 9 August 2026

**Repository:** `Ebunona1/half_cheetah_rle`

**Scope:** Add the group-approved source, configuration, and test file structure without implementing SAC, DDPG, shared utilities, or training behaviour.

## Context

The group approved separate SAC and DDPG agent and network modules, a shared utility layer, environment helpers, and corresponding test locations. The scaffold establishes those agreed locations while leaving both algorithm implementations unconstrained.

## Scaffold principles

- Create structure only: no classes, functions, imports, configuration values, or algorithm behaviour.
- Use the Python package filename `__init__.py` in every package directory.
- Give each new Python file a one-line module docstring describing its intended location without defining its interface.
- Give each new YAML file a short comment identifying its intended configuration scope without choosing parameters or defaults.
- Remove the existing empty `src/agents/base_agent.py`; the approved structure uses `agent_protocol.py` instead.
- Preserve the existing contents of `scripts/train.py`, `scripts/evaluate.py`, `scripts/visualise.py`, `configs/config.yaml`, and `src/__init__.py`.
- Do not create tracked placeholders for `checkpoints/` or `logs/`; both are ignored runtime-output directories and can be created when needed.

## Approved repository structure

```text
half_cheetah_rle/
├── .gitignore
├── README.md
├── pyproject.toml
├── uv.lock
├── configs/
│   ├── config.yaml
│   ├── sac.yaml
│   └── ddpg.yaml
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── agent_protocol.py
│   │   ├── sac_agent.py
│   │   └── ddpg_agent.py
│   ├── networks/
│   │   ├── __init__.py
│   │   ├── common.py
│   │   ├── sac.py
│   │   └── ddpg.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── replay_buffer.py
│   │   ├── actions.py
│   │   ├── target_updates.py
│   │   ├── seeding.py
│   │   ├── checkpoints.py
│   │   └── metrics.py
│   └── envs/
│       ├── __init__.py
│       ├── factory.py
│       └── wrappers.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── visualise.py
└── tests/
    ├── test_replay_buffer.py
    ├── test_shared_utils.py
    ├── test_agent_contract.py
    ├── test_sac.py
    ├── test_ddpg.py
    └── test_integration.py
```

## README changes

The README will remain the contributor entry point for environment setup. It will retain the existing uv commands, interpreter paths, and PyCharm, Visual Studio Code, Spyder, and editor-neutral workflows.

It will also list the initially available packages and their roles:

- Core: `torch`, `gymnasium[mujoco]`, `numpy`, and `pyyaml`.
- Monitoring and visualisation: `tensorboard`, `matplotlib`, `pandas`, `imageio`, and `imageio-ffmpeg`.
- Development: `pytest`, `pytest-cov`, and `ruff`.

The README will state that `tqdm` and `stable-baselines3` are not initially installed, with Stable-Baselines3 identified only as a possible future baseline dependency.

## Verification

The scaffold is complete when:

1. Every approved tracked path exists and `base_agent.py` does not.
2. New Python modules contain only their module docstrings.
3. New YAML files contain only their scope comments.
4. Every source module can be imported without error.
5. The placeholder test modules compile and import without errors. Pytest is expected to report no tests until implementation begins.
6. Ruff, lockfile, dependency-import, and `HalfCheetah-v5` smoke checks still pass.
7. The README contains the package inventory and all agreed editor workflows.

## Outcome

The repository will expose the agreed collaboration boundaries without committing either contributor to an unapproved SAC or DDPG implementation. Each team member can open the repository, run `uv sync`, select the shared environment in their preferred editor, see the initially available dependencies, and begin work in the agreed files.
