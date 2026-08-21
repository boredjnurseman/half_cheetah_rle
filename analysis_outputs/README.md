# Statistical analysis outputs

This directory contains the outputs exported by the final executed statistical
analysis notebook, [`RLE_GA2_statistical_analysis.ipynb`](../notebooks/RLE_GA2_statistical_analysis.ipynb).
The notebook writes the same collection when `ANALYSIS_EXPORT_DIR` is set, or
to `outputs/statistical_analysis` by default.

## Contents

- `figures/` contains 13 report and appendix figures in both PNG and vector PDF
  formats.
- The CSV files contain the validation checks, derived endpoints, curve
  summaries, model outputs and reward-decomposition results used in the
  analysis.
- `RLE_GA2_analysis_outputs_full.zip` preserves the complete, unchanged output
  bundle produced by the final notebook run.

The full archive also contains `raw_metrics.csv` (165.4 MB) and
`robustness_raw.csv` (225.2 MB). These two row-level tables exceed GitHub's
100 MB per-file limit, so they are retained in the 25 MB compressed archive
rather than duplicated as loose files. All other figures and tables are
available directly in this directory for convenient review.

## Output groups

| Group | Files |
| --- | --- |
| Coverage and validation | `data_coverage.csv`, `input_validation.csv`, `robustness_validation.csv`, `reward_decomposition_validation.csv` |
| Derived endpoints and curves | `run_level_endpoints.csv`, `aulc_endpoints.csv`, `sample_efficiency_endpoints.csv`, `robustness_endpoints.csv`, `evaluation_by_step.csv`, `benchmark_learning_curve_summary.csv`, `wind_curve_summary.csv` |
| Statistical models | `performance_mixed_model_*.csv`, `aulc_mixed_model_*.csv`, `additional_mixed_model_*.csv`, `additional_model_fit.csv`, `model_diagnostics.csv`, `endpoint_registry.csv` |
| Reward decomposition | `reward_decomposition_algorithm_summary.csv`, `reward_decomposition_seed_algorithm.csv`, `reward_decomposition_runs.csv`, `reward_decomposition_episodes.csv` |
| Exploratory trajectory analysis | `trajectory_log_separation_curve_summary.csv`, `exploratory_separation_run_summaries.csv` |
