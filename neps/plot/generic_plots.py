"""Plots, with the CSV of their points, saved to the summary folder by
`neps.run(..., live_plots=True)`.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any, Literal

from matplotlib.figure import Figure

from neps.optimizers.optimizer import Artifact, ArtifactType

if TYPE_CHECKING:
    from neps.state.trial import Trial
    from neps.status.summary import ResourceUsage


def _objectives(trial: Trial) -> list[float]:
    assert trial.report is not None
    score = trial.report.objective_to_minimize
    assert score is not None
    if isinstance(score, Sequence):
        return [float(s) for s in score]
    return [float(score)]


def _trial_resource_value(trial: Trial, kind: Literal["cost", "time"]) -> float | None:
    """User-exposed evaluation cost/time of a trial, if reported."""
    assert trial.report is not None
    if kind == "cost":
        value = trial.report.cost
    elif trial.report.evaluation_duration is not None:
        value = trial.report.evaluation_duration
    elif trial.metadata.time_started is not None and trial.metadata.time_end is not None:
        value = trial.metadata.time_end - trial.metadata.time_started
    else:
        value = None
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def non_dominated_mask(points: Sequence[Sequence[float]]) -> list[bool]:
    """Mask of non-dominated points under minimization of every dimension.

    A point is on the front unless another point is at least as good in
    every dimension and strictly better in one. Duplicate points are both
    kept on the front (neither strictly dominates the other).
    """
    mask: list[bool] = []
    for i, point in enumerate(points):
        dominated = any(
            i != j
            and all(other[k] <= point[k] for k in range(len(point)))
            and any(other[k] < point[k] for k in range(len(point)))
            for j, other in enumerate(points)
        )
        mask.append(not dominated)
    return mask


def _best_so_far_steps(
    xs: Sequence[float], values: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Step points (x, running-minimum) at each strict improvement."""
    step_xs: list[float] = []
    step_ys: list[float] = []
    best = math.inf
    for x, value in zip(xs, values, strict=True):
        if value < best:
            best = value
            step_xs.append(x)
            step_ys.append(value)
    return step_xs, step_ys


IncumbentXAxis = Literal["auto", "evaluations", "cost", "time"]


def plot_incumbent_trajectory(
    trials: Sequence[Trial],
    cumulative_usage: Sequence[ResourceUsage],
    incumbent_ids: Collection[str] = (),
    *,
    x_axis: IncumbentXAxis = "auto",
) -> list[Artifact]:
    """Plot every evaluated objective and the incumbent (anytime performance).

    Args:
        trials: The evaluated trials, in chronological order.
        cumulative_usage: The usage of the run up to and including each trial.
        incumbent_ids: The ids of the trials that became the incumbent. Only
            used to mark rows in the CSV; the plotted step is always the
            running minimum of objective 0. If empty, rows are marked by
            whether the trial improved any objective's best-so-far.
        x_axis: What the horizontal axis shows. `"auto"` uses cumulative
            cost if any trial reported a cost, otherwise evaluations.

    Returns:
        The figure and a CSV with one row per trial: its cumulative usage, its
        objective(s), the incumbent objective(s) so far and whether it became
        the incumbent.
    """
    if not trials:
        raise ValueError("Cannot plot an incumbent trajectory without trials.")
    if x_axis not in ("auto", "evaluations", "cost", "time"):
        raise ValueError(
            "x_axis must be one of 'auto', 'evaluations', 'cost' or 'time', "
            f"got {x_axis!r}."
        )
    effective_axis: Literal["evaluations", "cost", "time"]
    if x_axis == "auto":
        effective_axis = (
            "cost" if any(u.cost for u in cumulative_usage) else "evaluations"
        )
    else:
        effective_axis = x_axis
    xs = [float(getattr(u, effective_axis)) for u in cumulative_usage]
    xlabel = {
        "cost": "Cumulative cost",
        "time": "Cumulative time",
        "evaluations": "Evaluations",
    }[effective_axis]

    all_objectives = [_objectives(t) for t in trials]
    n_objectives = len(all_objectives[0])
    objectives = [o[0] for o in all_objectives]

    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot()
    ax.scatter(xs, objectives, s=12, alpha=0.4, color="tab:gray", label="Evaluated")

    step_xs, step_ys = _best_so_far_steps(xs, objectives)
    ax.step(
        [*step_xs, xs[-1]],
        [*step_ys, step_ys[-1]],
        where="post",
        color="tab:blue",
        label="Incumbent",
    )
    # Multi-objective: also show each further objective's best-so-far.
    for j in range(1, n_objectives):
        j_xs, j_ys = _best_so_far_steps(xs, [o[j] for o in all_objectives])
        ax.step(
            [*j_xs, xs[-1]],
            [*j_ys, j_ys[-1]],
            where="post",
            linestyle="--",
            label=f"Objective {j} incumbent",
        )

    ax.set(
        xlabel=xlabel,
        ylabel="Objective to minimize",
        title="Incumbent trajectory",
    )
    ax.legend()

    rows: list[dict[str, Any]] = []
    bests = [math.inf] * n_objectives
    for trial, usage, objs in zip(trials, cumulative_usage, all_objectives, strict=True):
        improved = any(o < bests[j] for j, o in enumerate(objs))
        bests = [min(bests[j], o) for j, o in enumerate(objs)]
        row: dict[str, Any] = {
            "trial_id": trial.id,
            **usage.to_trajectory_dict(),
            "objective_to_minimize": objs[0],
            "incumbent_objective_to_minimize": bests[0],
            "is_incumbent": trial.id in incumbent_ids if incumbent_ids else improved,
        }
        for j in range(1, n_objectives):
            row[f"objective_{j}"] = objs[j]
            row[f"incumbent_objective_{j}"] = bests[j]
        rows.append(row)

    return [
        Artifact("incumbent_trajectory", fig, ArtifactType.FIGURE),
        Artifact("incumbent_trajectory", rows, ArtifactType.CSV),
    ]


def plot_pareto_front(
    trials: Sequence[Trial],
    pareto_ids: Collection[str] | None = None,
    *,
    x_objective: int = 0,
    y_objective: int = 1,
    name: str = "pareto_front",
) -> list[Artifact]:
    """Plot two objectives against each other highlighting the Pareto front.

    Args:
        trials: The evaluated trials.
        pareto_ids: The ids of the trials on the Pareto front. Computed
            from all objectives if not given.
        x_objective: Index of the objective on the horizontal axis.
        y_objective: Index of the objective on the vertical axis.
        name: Artifact name (file stem) for the figure and CSV.

    Returns:
        The figure and a CSV with one row per trial: its objectives and whether
        it is on the Pareto front.
    """
    if not trials:
        raise ValueError("Cannot plot a Pareto front without trials.")
    objectives = [_objectives(t) for t in trials]
    n_objectives = len(objectives[0])
    if not (0 <= x_objective < n_objectives and 0 <= y_objective < n_objectives):
        raise ValueError(
            f"x_objective/y_objective must be in [0, {n_objectives}), "
            f"got {x_objective}/{y_objective}."
        )
    if pareto_ids is None:
        pareto_ids = {
            t.id
            for t, on in zip(trials, non_dominated_mask(objectives), strict=True)
            if on
        }

    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot()
    ax.scatter(
        [o[x_objective] for o in objectives],
        [o[y_objective] for o in objectives],
        s=12,
        alpha=0.4,
        color="tab:gray",
        label="Evaluated",
    )
    front = sorted(
        (o[x_objective], o[y_objective])
        for t, o in zip(trials, objectives, strict=True)
        if t.id in pareto_ids
    )
    if front:
        ax.step(
            [p[0] for p in front],
            [p[1] for p in front],
            where="post",
            marker="o",
            color="tab:red",
            label="Pareto front",
        )
    ax.set(
        xlabel=f"Objective {x_objective}",
        ylabel=f"Objective {y_objective}",
        title="Pareto front",
    )
    ax.legend()

    rows = [
        {
            "trial_id": t.id,
            **{f"objective_{j}": o[j] for j in range(len(o))},
            "on_pareto_front": t.id in pareto_ids,
        }
        for t, o in zip(trials, objectives, strict=True)
    ]

    return [
        Artifact(name, fig, ArtifactType.FIGURE),
        Artifact(name, rows, ArtifactType.CSV),
    ]


def plot_pareto_cost_tradeoff(
    trials: Sequence[Trial],
    *,
    objective_index: int = 0,
    cost_kind: Literal["cost", "time"] = "cost",
) -> list[Artifact]:
    """Plot an objective against evaluation cost/time, highlighting its Pareto front.

    The front is computed by minimizing *all* objectives plus the resource
    (cost or time) jointly, so a trial is only on the front if no other
    trial is at least as good on every objective and cheaper/faster.
    Trials without a finite reported resource value are excluded; if no
    trial reports one, no artifacts are produced.

    Args:
        trials: The evaluated trials.
        objective_index: Which objective to plot on the vertical axis.
        cost_kind: `"cost"` uses the user-reported evaluation cost,
            `"time"` uses the measured evaluation duration.

    Returns:
        The figure and a CSV (`trial_id`, objectives, resource,
        `on_pareto_front`), or an empty list if no trial reports the resource.
    """
    if cost_kind not in ("cost", "time"):
        raise ValueError(f"cost_kind must be 'cost' or 'time', got {cost_kind!r}.")

    eligible: list[tuple[Trial, list[float], float]] = []
    for trial in trials:
        objectives = _objectives(trial)
        if not 0 <= objective_index < len(objectives):
            continue
        value = _trial_resource_value(trial, cost_kind)
        if value is None or not all(math.isfinite(o) for o in objectives):
            continue
        eligible.append((trial, objectives, value))
    if not eligible:
        return []

    mask = non_dominated_mask([[*objs, value] for _, objs, value in eligible])

    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot()
    ax.scatter(
        [value for _, _, value in eligible],
        [objs[objective_index] for _, objs, _ in eligible],
        s=12,
        alpha=0.4,
        color="tab:gray",
        label="Evaluated",
    )
    front = sorted(
        (value, objs[objective_index])
        for (_, objs, value), on in zip(eligible, mask, strict=True)
        if on
    )
    ax.step(
        [p[0] for p in front],
        [p[1] for p in front],
        where="post",
        marker="o",
        color="tab:red",
        label="Pareto front",
    )
    resource_label = "Evaluation cost" if cost_kind == "cost" else "Evaluation time"
    ax.set(
        xlabel=resource_label,
        ylabel=f"Objective {objective_index} to minimize",
        title=f"Pareto front: objective vs {cost_kind}",
    )
    ax.legend()

    rows = [
        {
            "trial_id": t.id,
            **{f"objective_{j}": objs[j] for j in range(len(objs))},
            cost_kind: value,
            "on_pareto_front": on,
        }
        for (t, objs, value), on in zip(eligible, mask, strict=True)
    ]

    return [
        Artifact(f"pareto_front_{cost_kind}", fig, ArtifactType.FIGURE),
        Artifact(f"pareto_front_{cost_kind}", rows, ArtifactType.CSV),
    ]
