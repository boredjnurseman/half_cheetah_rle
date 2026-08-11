# Pendulum SAC MVP Design

**Date:** 12 August 2026

**Scope:** Build an end-to-end Soft Actor-Critic demonstration on `Pendulum-v1` using uniform replay. The MVP includes training, periodic deterministic evaluation, best-policy checkpointing, CSV and TensorBoard metrics, and MP4 rollout generation.

## Success criterion

The trained policy succeeds when its deterministic mean return is at least `-250` across five evaluation episodes.

Two execution presets are required:

- A smoke preset that validates environment interaction, replay insertion, one or more SAC updates, evaluation, and artifact paths without attempting to learn the task.
- A full local preset intended to achieve the success criterion and generate the final checkpoint, metrics, and video.

Codex may run unit tests and the inexpensive smoke preset. Full training, five-episode performance evaluation, TensorBoard monitoring, and MP4 encoding are handed to the user with exact commands so long-running work does not consume usage credits.

All new or modified code and documentation uses British English, including `normalised` in identifiers, docstrings, comments, CLI help, and metric labels. Every touched Python module, public class, and public function has a useful docstring, with concise comments for non-obvious reinforcement-learning and lifecycle logic.

## Architecture

The existing three-script scaffold remains in place:

- `scripts/train.py` owns environment interaction, replay insertion, SAC updates, metric recording, periodic evaluation, and best-checkpoint selection.
- `scripts/evaluate.py` loads the best checkpoint and reports deterministic return statistics over a configurable number of episodes.
- `scripts/visualise.py` loads the same checkpoint and renders one deterministic rollout to MP4.

Supporting responsibilities remain outside the scripts:

- `src/utils/actions.py` converts between normalised policy actions and environment action bounds.
- `src/utils/checkpoints.py` serializes and reconstructs the evaluation policy and its metadata.
- `src/utils/metrics.py` owns CSV and TensorBoard metric writers.
- An evaluation helper owns deterministic rollout aggregation so training and standalone evaluation use identical semantics.

No experiment-runner framework, callbacks system, prioritized replay, or training-resume mechanism is introduced for this MVP.

## Action representation

The SAC actor emits normalised actions in `[-1, 1]`. Pendulum expects actions in `[-2, 2]`, so normalised actions are scaled immediately before `env.step`:

```text
normalised actor action [-1, 1]
              ↓
scale using environment low/high bounds
              ↓
Pendulum environment action [-2, 2]
```

Replay stores normalised actions. Consequently, both replayed critic actions and actions produced during SAC target and actor calculations share the same representation. HalfCheetah's `[-1, 1]` action bounds make the same conversion an identity operation.

Warm-up actions are sampled uniformly in normalised action space, scaled for the environment, and stored in normalised form. Evaluation and visualization apply the same scaling boundary.

## Training data flow

1. Load and validate the selected YAML configuration.
2. Derive component seeds and seed global generators, the environment, and replay sampling.
3. Construct `Pendulum-v1`, `SACAgent`, and uniform `ReplayBuffer` instances.
4. Use normalised random actions during the configured warm-up period; use stochastic actor actions afterward.
5. Scale the normalised action only for `env.step`.
6. Store normalised action, reward, next observation, and Gymnasium `terminated` in replay. Do not combine `truncated` into the stored terminal flag.
7. Reset the environment when either `terminated` or `truncated` is true.
8. Once replay contains at least one batch, call `agent.update(replay.select_batch(batch_size).batch)` at the configured update frequency.
9. Record episode and update metrics to CSV and TensorBoard.
10. At each evaluation interval, run five deterministic episodes using a separate evaluation environment.
11. Replace `best.pt` only when the new mean evaluation return exceeds the previous best.

## Checkpoint contract

`best.pt` is an evaluation checkpoint rather than a resumable training checkpoint. It contains:

- actor state dictionary;
- observation and action dimensions;
- hidden dimensions and activation name;
- environment identifier and environment keyword arguments;
- action-space lower and upper bounds;
- training step at which the checkpoint was selected;
- mean evaluation return used for selection.

Loading the checkpoint reconstructs an actor on the requested device and validates the required metadata. Critics, optimiser states, replay contents, and entropy-temperature state are excluded.

## Metrics and artifacts

Both CSV and TensorBoard receive the same core metrics:

- episode return and episode length;
- critic, Q1, Q2, actor, and temperature losses;
- current entropy temperature;
- deterministic evaluation mean and standard deviation;
- environment steps and update count.

Default artifact locations are:

```text
outputs/
├── checkpoints/pendulum/best.pt
├── metrics/pendulum/training.csv
├── tensorboard/pendulum/
└── videos/pendulum-best.mp4
```

Parent directories are created when first needed. Evaluation and visualization report a clear error when the checkpoint does not exist or lacks required metadata.

## Command-line interface

The supported workflows are:

```bash
# Inexpensive structural validation
uv run python scripts/train.py --config configs/smoke_test.yaml

# Full training, run locally by the user
uv run python scripts/train.py --config configs/sac.yaml

# Five deterministic episodes and threshold check, run locally by the user
uv run python scripts/evaluate.py \
  --checkpoint outputs/checkpoints/pendulum/best.pt \
  --episodes 5 \
  --threshold -250

# Deterministic MP4 rollout, run locally by the user
uv run python scripts/visualise.py \
  --checkpoint outputs/checkpoints/pendulum/best.pt \
  --output outputs/videos/pendulum-best.mp4
```

The evaluator exits successfully when the mean return meets the optional threshold and non-zero when it does not. All scripts provide concise argument errors for missing files, invalid episode counts, invalid configuration values, and incompatible checkpoint metadata.

## Configuration presets

`configs/smoke_test.yaml` uses small networks, a small replay capacity and batch size, a short warm-up, and a bounded number of environment steps. Its purpose is structural verification only.

`configs/sac.yaml` uses the full Pendulum training budget. It configures at least:

- environment identifier and keyword arguments;
- run seed and device preference;
- network architecture and activation;
- actor, critic, and temperature learning rates;
- discount, Polyak coefficient, and initial temperature;
- replay capacity, batch size, warm-up steps, total steps, and update frequency;
- evaluation interval and episode count;
- CSV, TensorBoard, and checkpoint destinations.

Configuration loading rejects missing required keys, non-positive counts or learning rates, invalid discount or Polyak values, and a batch size larger than replay capacity.

## Testing boundary

Automated tests cover:

- normalised action scaling at lower bound, midpoint, and upper bound;
- normalised actions being the values stored in replay while scaled actions reach the environment;
- checkpoint save/load producing identical deterministic actor output;
- evaluation mean and standard-deviation aggregation;
- best-checkpoint replacement only on strict improvement;
- configuration validation failures;
- a tiny Pendulum collection-and-update path that remains finite and writes expected lightweight artifacts.

The smoke path must be short enough for routine local and Codex verification. It does not assert learning performance and does not render video. The `-250` performance threshold and MP4 output are verified only through the user-run full commands.
