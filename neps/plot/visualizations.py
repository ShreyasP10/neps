"""On-demand optimization visualizations for a NePS run.

`neps.run(..., live_plots=True)` (or its `visualizations=True` alias)
refreshes these plots in the run's `summary/` folder after every trial
update. `plot_visualizations` generates/updates the same plots explicitly,
at any time, for any run directory — including runs that were executed
without live plots enabled.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from neps.optimizers.optimizer import ArtifactType
from neps.plot.generic_plots import (
    IncumbentXAxis,
    non_dominated_mask,
    plot_incumbent_trajectory,
    plot_pareto_cost_tradeoff,
    plot_pareto_front,
)
from neps.state.neps_state import NePSState
from neps.status.summary import SummaryWriter, cumulative_resource_usage
from neps.utils.files import get_file_writer

if TYPE_CHECKING:
    from neps.state.trial import Trial

logger = logging.getLogger(__name__)

PlotKind = Literal["incumbent", "pareto"]


def _trial_sort_key(trial: Trial) -> tuple[float, str]:
    sampled_at = trial.metadata.time_sampled
    # NaN (e.g. imported trials) sorts last instead of poisoning comparisons.
    primary = (
        sampled_at
        if sampled_at is not None and not math.isnan(sampled_at)
        else float("inf")
    )
    return (primary, trial.id)


def _sorted_valid_trials(root_directory: Path) -> tuple[list[Trial], str | None]:
    state = NePSState.create_or_load(path=root_directory, load_only=True)
    trials_by_id = state._trial_repo.get_valid_evaluated_trials()
    trials = sorted(trials_by_id.values(), key=_trial_sort_key)
    fidelity_name = SummaryWriter.from_directory(root_directory).fidelity_name
    return trials, fidelity_name


def _objectives_of(trial: Trial) -> list[float]:
    assert trial.report is not None
    score = trial.report.objective_to_minimize
    assert score is not None
    if isinstance(score, Sequence):
        return [float(s) for s in score]
    return [float(score)]


def _incumbent_ids(trials: Sequence[Trial]) -> set[str]:
    """Trials that improved the best-so-far of at least one objective."""
    ids: set[str] = set()
    bests: list[float] = []
    for trial in trials:
        objectives = _objectives_of(trial)
        if not bests:
            bests = [float("inf")] * len(objectives)
        if any(o < bests[j] for j, o in enumerate(objectives)):
            ids.add(trial.id)
        bests = [min(bests[j], o) for j, o in enumerate(objectives)]
    return ids


def plot_visualizations(
    root_directory: str | Path,
    *,
    plots: Sequence[PlotKind] = ("incumbent", "pareto"),
    include_cost_objective: bool = True,
    cost_kind: Literal["cost", "time"] = "cost",
    incumbent_x_axis: IncumbentXAxis = "auto",
    output_dir: str | Path | None = None,
    extension: str = "png",
    dpi: int = 100,
) -> dict[str, Path]:
    """Generate/update optimization visualizations for an existing run.

    Args:
        root_directory: The directory of a (possibly still running) NePS run.
        plots: Which visualizations to produce. `"incumbent"` shows the
            anytime best-so-far trajectory; `"pareto"` shows the Pareto
            front — between the first two objectives for multi-objective
            runs, and (if `include_cost_objective`) between the loss and
            the evaluation cost/time for every run.
        include_cost_objective: For the Pareto plot, also treat the
            evaluation cost/time as an additional objective to minimize
            and plot loss vs. resource trade-off.
        cost_kind: `"cost"` for the user-reported evaluation cost,
            `"time"` for the measured evaluation duration.
        incumbent_x_axis: Horizontal axis of the incumbent plot:
            `"auto"` (cost if reported, else evaluations), `"evaluations"`,
            `"cost"` or `"time"`.
        output_dir: Where to write the plots and their CSVs. Defaults to
            `<root_directory>/summary`, next to the other summary artifacts.
        extension: Image format for the figures (e.g. `"png"`, `"pdf"`).
        dpi: Image resolution.

    Returns:
        Mapping of written file names (figure and CSV) to their paths.

    Raises:
        FileNotFoundError: If no NePS run exists at `root_directory`.
        ValueError: If the run has no valid evaluated trials, or an
            unknown plot kind / axis was requested.
    """
    unknown = set(plots) - {"incumbent", "pareto"}
    if unknown:
        raise ValueError(
            f"Unknown plot kind(s) {sorted(unknown)}; expected subset of "
            "['incumbent', 'pareto']."
        )

    root = Path(root_directory)
    trials, fidelity_name = _sorted_valid_trials(root)
    if not trials:
        raise ValueError(f"No valid evaluated trials found in {root}.")

    n_objectives = len(_objectives_of(trials[0]))
    artifacts = []

    cumulative_usage = cumulative_resource_usage(trials, fidelity_name)
    if "incumbent" in plots:
        artifacts += plot_incumbent_trajectory(
            trials,
            cumulative_usage,
            _incumbent_ids(trials),
            x_axis=incumbent_x_axis,
        )

    if "pareto" in plots:
        points = [_objectives_of(t) for t in trials]
        pareto_ids = {
            t.id for t, on in zip(trials, non_dominated_mask(points), strict=True) if on
        }
        if n_objectives >= 2:
            artifacts += plot_pareto_front(trials, pareto_ids)
        if include_cost_objective:
            artifacts += plot_pareto_cost_tradeoff(
                trials, objective_index=0, cost_kind=cost_kind
            )

    out_dir = Path(output_dir) if output_dir is not None else root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for artifact in artifacts:
        writer = get_file_writer(artifact.artifact_type.value)
        if artifact.artifact_type is ArtifactType.FIGURE:
            file_path = out_dir / f"{artifact.name}.{extension}"
            writer.write(
                artifact.content, file_path.with_suffix(""), fmt=extension, dpi=dpi
            )  # type: ignore[attr-defined]
        elif artifact.artifact_type is ArtifactType.CSV:
            file_path = out_dir / f"{artifact.name}.csv"
            writer.write(artifact.content, file_path.with_suffix(""), index=False)  # type: ignore[attr-defined]
        else:  # pragma: no cover - generic plots only produce figure/CSV
            continue
        written[file_path.name] = file_path

    logger.info("Wrote %d visualization file(s) to %s.", len(written), out_dir)
    return written
