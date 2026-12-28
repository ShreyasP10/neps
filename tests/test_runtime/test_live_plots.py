"""Tests for `neps.run(..., live_plots=True)`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import neps
from neps.space.neps_spaces.parameters import Float, PipelineSpace


class _Space(PipelineSpace):
    x = Float(0.0, 1.0)


def _single_objective(x: float) -> dict:
    return {"objective_to_minimize": x, "cost": 1.0}


def _two_objectives(x: float) -> dict:
    return {"objective_to_minimize": [x, 1 - x]}


def _loss_vs_cost(x: float) -> dict:
    # Lower loss costs more: every trial trades off against the others.
    return {"objective_to_minimize": x, "cost": 2.0 - x}


def _run(root: Path, evaluate_pipeline: object, *, live_plots: bool) -> None:
    neps.run(
        evaluate_pipeline=evaluate_pipeline,  # type: ignore[arg-type]
        pipeline_space=_Space(),
        root_directory=root,
        optimizer="random_search",
        worker_evaluations_to_spend=3,
        live_plots=live_plots,
    )


def test_incumbent_trajectory_is_written(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _run(root, _single_objective, live_plots=True)

    assert (root / "summary" / "incumbent_trajectory.png").exists()
    table = pd.read_csv(root / "summary" / "incumbent_trajectory.csv")
    assert len(table) == 3
    assert table["cumulative_cost"].tolist() == [1.0, 2.0, 3.0]
    assert table["incumbent_objective_to_minimize"].is_monotonic_decreasing
    assert table["is_incumbent"].iloc[0]


def test_pareto_front_is_written(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _run(root, _two_objectives, live_plots=True)

    assert (root / "summary" / "pareto_front.png").exists()
    table = pd.read_csv(root / "summary" / "pareto_front.csv")
    assert len(table) == 3
    # All points trade off `x` against `1 - x`, so none dominates another
    assert table["on_pareto_front"].all()


def test_no_plots_by_default(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _run(root, _single_objective, live_plots=False)

    assert not list((root / "summary").glob("*.png"))
    assert not (root / "summary" / "incumbent_trajectory.csv").exists()


def test_visualizations_flag_enables_live_plots(tmp_path: Path) -> None:
    root = tmp_path / "results"
    neps.run(
        evaluate_pipeline=_single_objective,
        pipeline_space=_Space(),
        root_directory=root,
        optimizer="random_search",
        worker_evaluations_to_spend=3,
        visualizations=True,
    )
    assert (root / "summary" / "incumbent_trajectory.png").exists()


def test_cost_pareto_tradeoff_is_written(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _run(root, _loss_vs_cost, live_plots=True)

    assert (root / "summary" / "pareto_front_cost.png").exists()
    table = pd.read_csv(root / "summary" / "pareto_front_cost.csv")
    assert len(table) == 3
    # Loss and cost trade off exactly, so every trial is on the front.
    assert table["on_pareto_front"].all()


def test_multi_objective_writes_incumbent_and_pareto(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _run(root, _two_objectives, live_plots=True)

    assert (root / "summary" / "incumbent_trajectory.png").exists()
    assert (root / "summary" / "pareto_front.png").exists()


def test_on_demand_plot_visualizations(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _run(root, _loss_vs_cost, live_plots=False)
    assert not list((root / "summary").glob("*.png"))

    written = neps.plot_visualizations(root)
    assert "incumbent_trajectory.png" in written
    assert "pareto_front_cost.png" in written
    assert (root / "summary" / "incumbent_trajectory.png").exists()

    # Selecting a subset and a custom output directory works too.
    out = tmp_path / "viz"
    written = neps.plot_visualizations(
        root, plots=("incumbent",), output_dir=out, incumbent_x_axis="time"
    )
    assert set(written) == {"incumbent_trajectory.png", "incumbent_trajectory.csv"}
    assert (out / "incumbent_trajectory.png").exists()

    # Cost objective can be opted out of.
    written = neps.plot_visualizations(root, include_cost_objective=False)
    assert "pareto_front_cost.png" not in written


def test_on_demand_unknown_plot_kind_raises(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _run(root, _single_objective, live_plots=False)
    with pytest.raises(ValueError, match="Unknown plot kind"):
        neps.plot_visualizations(root, plots=("bogus",))  # type: ignore[arg-type]
