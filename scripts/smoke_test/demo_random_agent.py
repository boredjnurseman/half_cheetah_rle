"""End-to-end smoke test for the evaluation pipeline on HalfCheetah-v5.

Runs a short 3-episode test using an untrained random agent to verify:
1. Environment instantiation & RewardDecompositionWrapper reward components.
2. TensorBoard & CSV logging with MetricLogger.
3. Checkpoint saving & loading with CheckpointManager.
4. Video rendering of agent rollouts to .mp4.
"""

import sys
from pathlib import Path

# Ensure repository root is in Python module search path
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np

from scripts.smoke_test.smoke_eval import evaluate_agent
from scripts.smoke_test.smoke_visualise import render_agent_rollout
from src.utils.checkpoints import CheckpointManager
from src.utils.log_metrics import MetricLogger
from src.utils.seeding import derive_component_seeds


def main() -> None:
    output_dir = Path("logs/pipeline_demo")
    print("=======================================================")
    print("   Running Evaluation Pipeline End-to-End Smoke Test    ")
    print("=======================================================")

    # 1. Initialise Seed Bundle
    seed_bundle = derive_component_seeds(run_seed=500336)
    print(f"\n[1/4] Derived Component Seeds from Run Seed {seed_bundle.run}:")
    print(f"      PyTorch: {seed_bundle.torch}, Environment: {seed_bundle.environment}")

    # 2. Initialise MetricLogger & CheckpointManager
    logger = MetricLogger(log_dir=output_dir, run_name="untrained_baseline")
    ckpt_mgr = CheckpointManager(checkpoint_dir=output_dir / "untrained_baseline" / "checkpoints")

    print(f"\n[2/4] Initialised MetricLogger at: {logger.log_dir}")
    print(f"      CSV Metrics path: {logger.csv_path}")

    # 3. Evaluate Untrained Policy (Dummy Random Agent)
    print("\n[3/4] Executing 3 Evaluation Episodes on HalfCheetah-v5...")
    def random_policy(obs: np.ndarray) -> np.ndarray:
        return np.random.uniform(-1.0, 1.0, size=(6,)).astype(np.float32)

    metrics = evaluate_agent(
        select_action_fn=random_policy,
        env_name="HalfCheetah-v5",
        num_episodes=3,
        base_seed=seed_bundle.environment,
    )

    # Render one further rollout to video for visual inspection. random_policy
    # draws from NumPy's unseeded global RNG, so this is an independent
    # rollout under the same env seed, not a literal replay of episode 0 above.
    video_output_path = output_dir / "untrained_baseline" / "videos" / "untrained_agent_demo.mp4"
    render_agent_rollout(
        select_action_fn=random_policy,
        video_path=video_output_path,
        env_name="HalfCheetah-v5",
        seed=seed_bundle.environment,
    )

    # Log aggregated results to TensorBoard & CSV
    summary = logger.log_evaluation(step=0, eval_metrics=metrics)

    print("\n      Evaluation Metrics Summary:")
    print(f"        Mean Return:          {summary.get('mean_return', 0.0):.2f} +/- {summary.get('std_return', 0.0):.2f}")
    print(f"        Forward Reward (v_x): {summary.get('mean_forward_return', 0.0):.2f}")
    print(f"        Control Torque Cost:  {summary.get('mean_ctrl_return', 0.0):.2f}")
    print(f"        Mean Velocity:        {summary.get('mean_velocity', 0.0):.2f} m/s")

    # 4. Save Dummy Checkpoint
    ckpt_path = ckpt_mgr.save_checkpoint(
        filename="step_0.pt",
        step=0,
        agent_state={"dummy_state": "untrained_random_policy"},
        metadata={"seed": seed_bundle.run, "env": "HalfCheetah-v5"},
        is_best=True,
    )
    print(f"\n[4/4] Saved Checkpoint to: {ckpt_path}")

    # Verify loading round-trip
    loaded = ckpt_mgr.load_checkpoint(ckpt_path)
    assert loaded["step"] == 0
    print(f"      Verified Checkpoint Load: Step {loaded['step']} successfully restored!")

    logger.close()
    print("\n=======================================================")
    print(" 🎉 PIPELINE DEMO COMPLETED SUCCESSFULLY!")
    print("=======================================================")


if __name__ == "__main__":
    main()
