# Statistical analysis notebook

`RLE_GA2_statistical_analysis.ipynb` is the final, fully executed Colab
notebook used for the report. It loads the 160 custom SAC and TD3 runs, the
matched Stable-Baselines3 benchmarks, wind sweeps, matched-trajectory
log-separation data and the precomputed final-policy reward decomposition.

The notebook validates the input grid before analysis, derives the final-return,
normalised AULC, threshold-attainment and wind-return-AUC endpoints, and fits
the mixed-effects and Cox models reported in the project. Individual figures
and result tables are exported without altering the raw experiment outputs.
The final exported bundle is versioned in
[`data_analysis_outputs/`](data_analysis_outputs/).

The reward-decomposition tables are produced locally by
`scripts/reward_decomposition.py` because policy reconstruction requires the
project source and final checkpoints. The notebook then reads those tables
from `Outputs/reward_decomposition` in Google Drive, or from paths supplied in
`ANALYSIS_REWARD_DECOMPOSITION_ROOTS`.

Run the submission-structure check from the repository root with:

```bash
uv run pytest tests/test_data_analysis_notebook_structure.py -q
```
