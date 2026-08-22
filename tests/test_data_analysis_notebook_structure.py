"""Structural regression checks for the submitted statistical notebook."""

import json
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "data_analysis"
    / "RLE_GA2_statistical_analysis.ipynb"
)


def test_reward_decomposition_loads_precomputed_outputs_without_git_clone() -> None:
    """Colab analysis must consume Drive tables rather than clone private code."""
    notebook = json.loads(NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    for forbidden in [
        "REPOSITORY_URL",
        "checkout_project_source",
        "GITHUB_TOKEN",
        "evaluate_reward_decomposition",
        "load_policy_checkpoint",
    ]:
        assert forbidden not in source

    for required in [
        "REWARD_DECOMPOSITION_ROOTS",
        "ANALYSIS_REWARD_DECOMPOSITION_ROOTS",
        "def load_reward_decomposition_outputs(",
        "reward_decomposition_episodes.csv",
        "reward_decomposition_runs.csv",
        "reward_decomposition_seed_algorithm.csv",
        "reward_decomposition_algorithm_summary.csv",
        "reward_decomposition_validation.csv",
        "No precomputed reward-decomposition directory was found",
    ]:
        assert required in source


def test_notebook_is_fully_executed_top_to_bottom_without_errors() -> None:
    """The submitted notebook must contain one complete, ordered execution."""
    notebook = json.loads(NOTEBOOK.read_text())
    code_cells = [
        cell for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]
    execution_counts = [cell.get("execution_count") for cell in code_cells]
    stored_errors = [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]

    assert code_cells
    assert execution_counts == list(range(1, len(code_cells) + 1))
    assert not stored_errors
