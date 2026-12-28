"""Unit tests for the generic visualization builders."""

from __future__ import annotations

import pytest

from neps.plot.generic_plots import (
    non_dominated_mask,
    plot_incumbent_trajectory,
    plot_pareto_cost_tradeoff,
    plot_pareto_front,
)
from neps.state.trial import Trial
from neps.status.summary import ResourceUsage, cumulative_resource_usage


def _trial(
    trial_id: str,
    objective: float | list[float],
    *,
    cost: float | None = None,
    duration: float | None = None,
) -> Trial:
    return Trial(
        config={"x": 0.0},
        metadata=Trial.MetaData(
            id=trial_id,
            location=".",
            state=Trial.State.SUCCESS,
            previous_trial_id=None,
            previous_trial_location=None,
            sampling_worker_id="w0",
            time_sampled=float(trial_id),
            time_started=0.0,
            time_end=duration,
            evaluation_duration=duration,
        ),
        report=Trial.Report(
            objective_to_minimize=objective,
            cost=cost,
            learning_curve=[objective] if not isinstance(objective, list) else None,  # type: ignore[arg-type]
            extra={},
            err=None,
            tb=None,
            reported_as="success",
            evaluation_duration=duration,
        ),
    )


def _csv_rows(artifacts: list) -> list[dict]:
    return artifacts[1].content


def test_non_dominated_mask_minimization() -> None:
    points = [
        [1.0, 10.0],  # on front (cheapest)
        [2.0, 5.0],  # on front (trade-off)
        [3.0, 6.0],  # dominated by the previous point
        [2.0, 5.0],  # duplicate: neither dominates strictly, stays on front
    ]
    assert non_dominated_mask(points) == [True, True, False, True]


def test_incumbent_trajectory_time_axis_and_multi_objective() -> None:
    trials = [
        _trial("1", [2.0, 5.0], duration=1.0),
        _trial("2", [1.0, 9.0], duration=2.0),
        _trial("3", [3.0, 4.0], duration=3.0),
    ]
    usage = cumulative_resource_usage(trials)
    artifacts = plot_incumbent_trajectory(trials, usage, x_axis="time")

    rows = _csv_rows(artifacts)
    assert [r["cumulative_time"] for r in rows] == [1.0, 3.0, 6.0]
    assert [r["incumbent_objective_to_minimize"] for r in rows] == [2.0, 1.0, 1.0]
    # Objective 1's best-so-far is tracked separately for MO runs.
    assert [r["incumbent_objective_1"] for r in rows] == [5.0, 5.0, 4.0]
    assert [r["is_incumbent"] for r in rows] == [True, True, True]


def test_incumbent_trajectory_rejects_unknown_axis() -> None:
    trials = [_trial("1", 1.0)]
    with pytest.raises(ValueError, match="x_axis"):
        plot_incumbent_trajectory(
            trials, cumulative_resource_usage(trials), x_axis="bogus"
        )  # type: ignore[arg-type]


def test_pareto_cost_tradeoff_front_and_csv() -> None:
    trials = [
        _trial("1", 1.0, cost=10.0),  # best loss, expensive -> front
        _trial("2", 2.0, cost=5.0),  # trade-off -> front
        _trial("3", 3.0, cost=9.0),  # worse and pricier than "2" -> dominated
    ]
    artifacts = plot_pareto_cost_tradeoff(trials, cost_kind="cost")
    assert artifacts[0].name == "pareto_front_cost"

    rows = _csv_rows(artifacts)
    assert [r["on_pareto_front"] for r in rows] == [True, True, False]
    assert [r["cost"] for r in rows] == [10.0, 5.0, 9.0]


def test_pareto_cost_tradeoff_time_uses_duration() -> None:
    trials = [
        _trial("1", 1.0, duration=10.0),
        _trial("2", 2.0, duration=1.0),
    ]
    artifacts = plot_pareto_cost_tradeoff(trials, cost_kind="time")
    rows = _csv_rows(artifacts)
    assert artifacts[0].name == "pareto_front_time"
    assert [r["time"] for r in rows] == [10.0, 1.0]
    assert all(r["on_pareto_front"] for r in rows)


def test_pareto_cost_tradeoff_without_costs_is_empty() -> None:
    trials = [_trial("1", 1.0), _trial("2", 2.0)]
    assert plot_pareto_cost_tradeoff(trials, cost_kind="cost") == []


def test_pareto_front_custom_axes_and_computed_front() -> None:
    trials = [
        _trial("1", [1.0, 10.0, 100.0]),
        _trial("2", [2.0, 5.0, 50.0]),
        _trial("3", [3.0, 6.0, 1.0]),
    ]
    # Axes 1 vs 2: no single point dominates in all three objectives here
    # except check via computed front in full objective space.
    artifacts = plot_pareto_front(trials, x_objective=1, y_objective=2)
    rows = _csv_rows(artifacts)
    assert [r["objective_2"] for r in rows] == [100.0, 50.0, 1.0]
    assert [r["on_pareto_front"] for r in rows] == [True, True, True]

    with pytest.raises(ValueError, match="x_objective"):
        plot_pareto_front(trials, x_objective=0, y_objective=5)


def test_cumulative_usage_helper_sanity() -> None:
    trials = [_trial("1", 1.0, cost=2.0, duration=1.0)]
    usage: ResourceUsage = cumulative_resource_usage(trials)[0]
    assert usage.evaluations == 1
    assert usage.cost == 2.0
    assert usage.time == 1.0
