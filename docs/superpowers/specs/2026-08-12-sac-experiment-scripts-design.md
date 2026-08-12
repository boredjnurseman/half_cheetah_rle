# SAC Experiment Scripts and Milestone Videos Design

## Goal

Prepare the SAC implementation for pull-request review with algorithm-specific
training, evaluation, and visualisation scripts; reproducible YAML presets for
HalfCheetah and Pendulum; and six deterministic HalfCheetah comparison videos
covering the policy before and during training.

The actual HalfCheetah training run and MP4 encoding are local user tasks.
Automated verification is limited to unit, integration, and short smoke tests.

## Command-line ownership

The generic script names are replaced by SAC-specific names:

```text
scripts/sac_train.py
scripts/sac_eval.py
scripts/sac_visualise.py
```

There are no compatibility wrappers named `train.py`, `evaluate.py`, or
`visualise.py`. DDPG can introduce its own algorithm-specific entry points
without sharing or dispatching through SAC scripts.

All three scripts remain environment-agnostic. YAML and checkpoint metadata
select the environment; the scripts contain no Pendulum- or HalfCheetah-only
branches.

## Configuration

The PR exposes three reproducible presets:

```text
configs/sac_half_cheetah.yaml
configs/sac_pendulum.yaml
configs/sac_smoke_test.yaml
```

Each preset contains environment, seed, device, model, optimiser, SAC,
training, evaluation, and artifact settings. `TrainingConfig` validates the
complete schema before an environment or output file is created.

The training section adds an explicit ordered list of milestone steps. The
HalfCheetah preset uses:

```yaml
milestone_steps: [0, 20000, 40000, 60000, 80000, 100000]
```

Explicit steps are preferred to an interval because they describe the intended
experiment directly and support future irregular comparisons without changing
code. Validation requires the list to be non-empty, unique, strictly
increasing, non-negative, and no greater than `total_steps`. Step zero is
required so the comparison always includes the untrained policy.

Artifact configuration declares one environment-specific root. `TrainingConfig`
derives a seed-specific run directory from `config.seed`, so changing the seed
cannot silently write into a misleading directory:

```yaml
artifacts:
  root: outputs/experiments/half-cheetah
```

For seed `500336`, the derived paths are:

```text
outputs/experiments/half-cheetah/seed-500336/checkpoints/best.pt
outputs/experiments/half-cheetah/seed-500336/checkpoints/milestones/
outputs/experiments/half-cheetah/seed-500336/metrics/training.csv
outputs/experiments/half-cheetah/seed-500336/tensorboard/
```

The Pendulum and smoke presets use their own artifact roots. Consequently,
neither environments nor seeds can overwrite one another. The seed appears
once in YAML as `seed`; output identity is always derived from that value.

## Training and checkpoint data flow

SAC remains stochastic during training. Warm-up actions are sampled uniformly
in normalised action space, and subsequent training actions are sampled from
the squashed Gaussian actor. Action scaling occurs only at the environment
boundary.

Before the first environment step, training evaluates the randomly initialised
actor deterministically and saves the step-zero milestone. At each later
configured milestone, it performs deterministic evaluation before saving that
actor snapshot. Evaluation uses `tanh(mu)` rather than sampling from the actor,
and uses a stable evaluation seed schedule so changes between milestones
primarily reflect learning rather than action or environment noise.

Milestone checkpoints are named with zero-padded step numbers:

```text
step-000000.pt
step-020000.pt
step-040000.pt
step-060000.pt
step-080000.pt
step-100000.pt
```

Each milestone is saved regardless of whether it improves performance. The
existing strict best-policy rule remains separate: `best.pt` is replaced only
when the evaluated mean return strictly improves. Evaluation-only checkpoints
continue to exclude replay data and optimiser state, so training is not
resumable from them.

Evaluation results are logged to CSV and TensorBoard at every milestone. If an
additional evaluation schedule is configured, duplicate evaluation at the same
step is avoided.

## Evaluation CLI

`scripts/sac_eval.py` loads one evaluation-only checkpoint and reports episode
returns, their mean, and population standard deviation. It retains the optional
acceptance threshold, returning exit status `1` when the mean is below that
threshold. Episodes must be positive, and missing or invalid checkpoints
produce clear errors.

## Visualisation CLI

`scripts/sac_visualise.py` supports two mutually exclusive modes.

Single-checkpoint mode:

```bash
uv run python scripts/sac_visualise.py \
  --checkpoint outputs/experiments/half-cheetah/seed-500336/checkpoints/best.pt \
  --output outputs/videos/half-cheetah/seed-500336/best.mp4
```

Milestone-directory mode:

```bash
uv run python scripts/sac_visualise.py \
  --checkpoint-dir outputs/experiments/half-cheetah/seed-500336/checkpoints/milestones \
  --output-dir outputs/videos/half-cheetah/seed-500336
```

Directory mode discovers only files matching `step-*.pt`, extracts and sorts
their numeric steps, rejects duplicate step numbers, and produces one MP4 per
checkpoint using the checkpoint stem as the output stem. It fails clearly when
no milestone checkpoints are found.

Every rollout uses deterministic `tanh(mu)` inference and the same user-visible
seed. Rendering occurs after training rather than inside the training loop, so
video encoding cannot interrupt or slow policy learning. Each environment is
closed even if frame collection or encoding fails.

## Dependencies and documentation

Gymnasium is installed with both `mujoco` and `classic-control` extras.
`classic-control` supplies `pygame-ce`, which Pendulum needs for RGB rendering;
MuJoCo supplies HalfCheetah simulation and rendering. ImageIO and
ImageIO-FFmpeg remain responsible for MP4 encoding.

The README dependency table will name the configured Gymnasium extras and the
transitive `pygame-ce` renderer. It will document smoke, full HalfCheetah,
evaluation, TensorBoard, single-video, and six-video commands using the renamed
SAC scripts. It will state explicitly which expensive commands the user runs
locally.

## Testing and acceptance

Automated tests cover:

- complete configuration loading and invalid milestone schedules;
- artifact paths derived from the configured seed;
- normalised action scaling and sampling;
- step-zero and scheduled milestone checkpoint creation;
- strict best-policy replacement independent of milestone saving;
- deterministic checkpoint evaluation;
- numeric milestone discovery and output naming;
- rollout termination on either Gymnasium termination flag;
- direct `--help` execution for all renamed scripts;
- the short Pendulum smoke training workflow.

The automated suite never runs full HalfCheetah training or MP4 encoding.

The local experiment is accepted when:

- all six HalfCheetah milestone checkpoints exist;
- `best.pt`, CSV metrics, and TensorBoard events exist;
- evaluation returns are finite;
- six MP4 files exist at steps 0, 20k, 40k, 60k, 80k, and 100k;
- every video uses the same seed and shows one complete deterministic rollout.
