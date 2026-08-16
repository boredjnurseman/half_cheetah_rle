"""Algorithm-agnostic 10-seed paired difference evaluator: Custom Agent vs SB3 Baseline.

Evaluates and compares policy performance across 10 canonical seeds at every
checkpoint milestone (0k, 20k, 40k, 60k, 80k, 100k steps).

Calculates:
1. Custom Agent Mean return +/- Std Dev & 95% Confidence Interval.
2. SB3 Baseline Mean return +/- Std Dev & 95% Confidence Interval.
3. Paired Differences Delta_i = (Custom_i - SB3_i) per seed with Mean, Std Dev,
   and 95% Confidence Interval bounds (Delta_mean +/- 1.96 * (std / sqrt(N))).
4. Explicit recording of missing or incomplete seed checkpoints.

Exports structured results to CSV and Markdown tables for publication reports.
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.utils.seeding import EXPERIMENT_SEEDS

MILESTONES = (0, 20000, 40000, 60000, 80000, 100000)


def calculate_statistics(values: list[float]) -> dict[str, float]:
    """Calculate mean, standard deviation, and 95% confidence interval margin.

    95% CI is calculated as: 1.96 * (std / sqrt(N)).
    """
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "ci95": float("nan"), "count": 0}

    n = len(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * (std / math.sqrt(n)) if n > 1 else 0.0

    return {"mean": mean, "std": std, "ci95": ci95, "count": n}


def read_checkpoint_metrics(
    csv_path: Path,
) -> dict[int, dict[str, float]]:
    """Read step -> {mean_return, std_return} mapping from a training CSV log."""
    if not csv_path.is_file():
        return {}

    results = {}
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("category") == "evaluation":
                try:
                    step = int(row["step"])
                    metric = row["metric"]
                    value = float(row["value"])
                    if step not in results:
                        results[step] = {}
                    results[step][metric] = value
                except (ValueError, KeyError):
                    continue

    return results


def run_paired_comparison(
    custom_root: Path,
    sb3_root: Path,
    seeds: tuple[int, ...] = EXPERIMENT_SEEDS,
    milestones: tuple[int, ...] = MILESTONES,
    algorithm_label: str = "SAC",
) -> tuple[list[dict[str, Any]], str]:
    """Compute paired differences across seeds at every milestone checkpoint.

    Returns:
        Tuple of (list of summary dicts per milestone, formatted Markdown table).
    """
    summary_rows = []
    markdown_lines = [
        f"# Paired Evaluation Comparison: Custom {algorithm_label} vs SB3 Baseline",
        f"**Seeds Evaluated**: {len(seeds)} (`{list(seeds)}`)",
        "",
        "| Step | Custom Mean ± 95% CI | SB3 Baseline Mean ± 95% CI | Paired Diff (Custom - SB3) ± 95% CI | Valid Seeds | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for step in milestones:
        custom_returns = []
        sb3_returns = []
        paired_diffs = []
        missing_seeds = []

        for seed in seeds:
            # Construct run paths for both Custom and SB3 arms matching naming convention
            custom_csv = custom_root / f"sac_uniform_relu_{seed}" / "metrics" / "training.csv"
            sb3_csv = sb3_root / f"sac_uniform_relu_{seed}" / "metrics" / "training.csv"

            custom_metrics = read_checkpoint_metrics(custom_csv).get(step, {})
            sb3_metrics = read_checkpoint_metrics(sb3_csv).get(step, {})

            custom_ret = custom_metrics.get("mean_return")
            sb3_ret = sb3_metrics.get("mean_return")

            if custom_ret is not None and sb3_ret is not None:
                custom_returns.append(custom_ret)
                sb3_returns.append(sb3_ret)
                paired_diffs.append(custom_ret - sb3_ret)
            else:
                missing_seeds.append(seed)

        custom_stats = calculate_statistics(custom_returns)
        sb3_stats = calculate_statistics(sb3_returns)
        diff_stats = calculate_statistics(paired_diffs)

        status_str = f"Complete ({diff_stats['count']}/{len(seeds)})" if not missing_seeds else f"Missing seeds: {missing_seeds}"

        custom_str = f"{custom_stats['mean']:.2f} ± {custom_stats['ci95']:.2f}" if not math.isnan(custom_stats['mean']) else "N/A"
        sb3_str = f"{sb3_stats['mean']:.2f} ± {sb3_stats['ci95']:.2f}" if not math.isnan(sb3_stats['mean']) else "N/A"
        diff_str = f"{diff_stats['mean']:+.2f} ± {diff_stats['ci95']:.2f}" if not math.isnan(diff_stats['mean']) else "N/A"

        markdown_lines.append(
            f"| {step:,} | {custom_str} | {sb3_str} | **{diff_str}** | {diff_stats['count']}/{len(seeds)} | {status_str} |"
        )

        summary_rows.append({
            "step": step,
            "custom_mean": custom_stats["mean"],
            "custom_std": custom_stats["std"],
            "custom_ci95": custom_stats["ci95"],
            "sb3_mean": sb3_stats["mean"],
            "sb3_std": sb3_stats["std"],
            "sb3_ci95": sb3_stats["ci95"],
            "paired_diff_mean": diff_stats["mean"],
            "paired_diff_std": diff_stats["std"],
            "paired_diff_ci95": diff_stats["ci95"],
            "valid_seed_count": diff_stats["count"],
            "missing_seeds": str(missing_seeds),
        })

    markdown_text = "\n".join(markdown_lines)
    return summary_rows, markdown_text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute 10-seed paired differences between Custom RL Agent and SB3 Baseline"
    )
    parser.add_argument(
        "--custom-root",
        type=Path,
        default=Path("outputs/experiments/half-cheetah"),
        help="Directory containing custom agent runs",
    )
    parser.add_argument(
        "--sb3-root",
        type=Path,
        default=Path("outputs/experiments/half-cheetah-sb3"),
        help="Directory containing SB3 baseline runs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/comparisons"),
        help="Directory to write paired difference CSV and Markdown reports",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="SAC",
        help="Algorithm label (SAC or DDPG)",
    )
    args = parser.parse_args()

    summary_rows, markdown_table = run_paired_comparison(
        custom_root=args.custom_root,
        sb3_root=args.sb3_root,
        algorithm_label=args.algorithm,
    )

    print("\n" + markdown_table + "\n")

    # Export CSV and Markdown files
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / f"{args.algorithm.lower()}_vs_sb3_paired_differences.csv"
    md_out = args.out_dir / f"{args.algorithm.lower()}_vs_sb3_paired_differences.md"

    if summary_rows:
        with csv_out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Exported paired difference CSV report to: {csv_out}")

    with md_out.open("w") as f:
        f.write(markdown_table)
    print(f"Exported paired difference Markdown report to: {md_out}")


if __name__ == "__main__":
    main()
