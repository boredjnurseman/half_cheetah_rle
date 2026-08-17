"""Plotting and publication-figure generation script for report deliverables."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_learning_curves(
    csv_paths: Sequence[str | Path],
    labels: Sequence[str],
    output_path: str | Path = "logs/figures/learning_curves.png",
    title: str = "HalfCheetah-v5: Evaluation Learning Curves",
) -> Path:
    """Plot Mean Return curves with shaded standard-deviation envelopes.

    Args:
        csv_paths: Paths to CSV evaluation logs (e.g. DDPG, SAC, SB3).
        labels: Label names for each curve in the legend.
        output_path: Target path to save the generated figure.
        title: Plot title text.

    Returns:
        Path to the saved plot image.
    """
    # Use high-resolution paper style for report figures (300 DPI)
    plt.style.use("seaborn-v0_8-paper" if "seaborn-v0_8-paper" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    # Distinct color palette for comparing multiple algorithms (e.g. DDPG, SAC, SB3)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for idx, (csv_path, label) in enumerate(zip(csv_paths, labels)):
        path = Path(csv_path)
        if not path.exists():
            print(f"Warning: CSV file not found: {path}")
            continue

        # Load CSV metrics recorded by MetricLogger
        df = pd.read_csv(path)
        steps = df["step"]
        mean_ret = df["mean_return"]
        std_ret = df["std_return"]

        color = colors[idx % len(colors)]
        # Plot mean evaluation return line
        ax.plot(steps, mean_ret, label=label, color=color, linewidth=2.0)
        # Plot shaded standard-deviation envelope (Mean +/- 1 Std Dev)
        ax.fill_between(
            steps,
            mean_ret - std_ret,
            mean_ret + std_ret,
            color=color,
            alpha=0.2,
        )

    # Configure axes formatting, labels, title, and grid
    ax.set_xlabel("Environment Steps", fontsize=12, fontweight="bold")
    ax.set_ylabel("Evaluation Mean Return", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=11, loc="lower right")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved publication figure to: {out_p}")
    return out_p


def plot_reward_decomposition(
    csv_path: str | Path,
    output_path: str | Path = "logs/figures/reward_decomposition.png",
) -> Path:
    """Plot Forward Velocity Reward vs Control Torque Penalty breakdown on twin y-axes."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV log not found: {path}")

    df = pd.read_csv(path)
    steps = df["step"]

    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)

    # Left y-axis: Forward velocity reward (m/s)
    color1 = "#2ca02c"
    ax1.set_xlabel("Environment Steps", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Forward Velocity Reward (v_x)", color=color1, fontsize=12, fontweight="bold")
    ax1.plot(steps, df["mean_forward_return"], color=color1, linewidth=2.0, label="Forward Reward")
    ax1.tick_params(axis="y", labelcolor=color1)

    # Right y-axis: Control torque penalty (-0.1 * sum(a^2))
    ax2 = ax1.twinx()
    color2 = "#d62728"
    ax2.set_ylabel("Control Torque Penalty (-0.1 * ||a||^2)", color=color2, fontsize=12, fontweight="bold")
    ax2.plot(steps, df["mean_ctrl_return"], color=color2, linewidth=2.0, linestyle="--", label="Control Penalty")
    ax2.tick_params(axis="y", labelcolor=color2)

    plt.title("HalfCheetah-v5: Reward Component Decomposition", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved reward decomposition figure to: {out_p}")
    return out_p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication figures from CSV evaluation logs.")
    parser.add_argument(
        "--csv",
        type=str,
        default="logs/pipeline_demo/untrained_baseline/eval_metrics.csv",
        help="Path to CSV log file",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="logs/figures/demo_learning_curve.png",
        help="Path to output PNG image",
    )
    args = parser.parse_args()

    demo_csv = Path(args.csv)
    if demo_csv.exists():
        plot_learning_curves(
            csv_paths=[demo_csv],
            labels=["Untrained Baseline"],
            output_path=args.out,
        )
    else:
        print(f"No CSV metrics file found at '{demo_csv}'. Run scripts/demo_random_agent.py first.")
