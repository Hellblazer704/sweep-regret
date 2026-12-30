"""Sweeps as aligned arrays, whatever the logs looked like."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FINISHED = "finished"
STOPPED = "stopped"  # someone or something ended it early: its real ending is unknown
FAILED = "failed"


@dataclass
class Run:
    name: str
    steps: np.ndarray
    values: np.ndarray
    seconds: np.ndarray | None = None
    status: str = FINISHED


@dataclass
class Sweep:
    """Runs on one grid of steps. `values` keeps the sign the user logged."""

    names: list[str]
    steps: np.ndarray  # int64, increasing
    values: np.ndarray  # runs x steps, NaN where the run logged NaN or nothing
    reported: np.ndarray  # runs x steps, whether the run logged anything there
    cost: np.ndarray  # runs x steps, compute used up to and including that step
    failed: np.ndarray
    mode: str = "min"
    metric: str = "value"
    cost_unit: str = "steps"
    dropped: int = 0  # runs left out because they had been stopped early
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.length = np.where(
            self.reported.any(1), self.reported.shape[1] - self.reported[:, ::-1].argmax(1), 0
        ).astype(np.int64)

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def max_step(self) -> int:
        return int(self.steps[-1])

    def losses(self) -> np.ndarray:
        """Values with the sign flipped if needed, so that smaller is better."""
        return self.values if self.mode == "min" else -self.values

    def score_at(self, keep: str) -> np.ndarray:
        """What a run is worth if it ends after each step: its best value so far, or its last."""
        x = np.where(self.reported, self.losses(), np.nan)
        if keep == "best":
            return np.fmin.accumulate(x, axis=1)
        if keep != "last":
            raise ValueError("keep must be 'best' or 'last'")
        return x

    def final(self, keep: str = "best") -> np.ndarray:
        """Final score of every run in full, smaller is better. Failed runs count as nothing."""
        out = np.full(self.n, np.nan)
        s = self.score_at(keep)
        ok = (self.length > 0) & ~self.failed
        out[ok] = s[ok, self.length[ok] - 1]
        return out

    def subset(self, idx: np.ndarray) -> Sweep:
        return Sweep(
            [self.names[i] for i in idx],
            self.steps,
            self.values[idx],
            self.reported[idx],
            self.cost[idx],
            self.failed[idx],
            self.mode,
            self.metric,
            self.cost_unit,
        )


def _as_int_steps(runs: list[Run]) -> tuple[list[np.ndarray], bool]:
    whole = all(np.all(np.mod(r.steps, 1) == 0) for r in runs)
    if whole:
        return [r.steps.astype(np.int64) for r in runs], False
    return [np.arange(1, len(r.steps) + 1, dtype=np.int64) for r in runs], True


def build(
    runs: list[Run], mode: str = "min", metric: str = "value", max_points: int = 100
) -> Sweep:
    """Put runs on one grid.

    Optuna compares runs at the exact same step, so a shared grid is used as it is. Runs that
    log at different steps (another batch size, say) are read at up to `max_points` common
    steps instead, taking the latest value each run had logged by then.
    """
    notes: list[str] = []
    clean: list[Run] = []
    for r in runs:
        steps = np.asarray(r.steps, float)
        values = np.asarray(r.values, float)
        if len(steps) != len(values):
            raise ValueError(f"run {r.name}: {len(steps)} steps but {len(values)} values")
        seconds = None if r.seconds is None else np.asarray(r.seconds, float)
        ok = np.isfinite(steps)
        steps, values = steps[ok], values[ok]
        seconds = None if seconds is None else seconds[ok]
        # A restarted run logs some steps twice. The later line wins.
        order = np.argsort(steps, kind="stable")
        s = steps[order]
        keep = np.append(s[1:] != s[:-1], True) if len(s) else np.zeros(0, bool)
        order = order[keep]
        v = np.where(np.isfinite(values[order]), values[order], np.nan)
        clean.append(
            Run(r.name, steps[order], v, None if seconds is None else seconds[order], r.status)
        )
    known = [r for r in clean if r.status != STOPPED]
    dropped = len(clean) - len(known)
    if dropped:
        notes.append(
            f"{dropped} of {len(clean)} runs had already been stopped early. Nobody knows how they "
            "would have ended, so they are left out. If they did end as planned, use "
            "--short-runs finished."
        )
        if dropped >= 0.2 * len(clean):
            notes.append(
                "This sweep looks pruned, and the runs left are the ones that survived. That makes "
                "every stopping rule look safer than it is. Use a sweep that ran in full."
            )
    known = [r for r in known if len(r.steps)]
    if not known:
        raise ValueError("no run has any logged values for this metric")
    if any((r.steps < 0).any() for r in known):
        raise ValueError("steps must not be negative")

    ints, renumbered = _as_int_steps(known)
    if renumbered:
        notes.append("Steps were not whole numbers, so reports are counted 1, 2, 3 instead.")
    union = np.unique(np.concatenate(ints))
    filled = sum(len(x) for x in ints) / (sum(np.searchsorted(union, x[-1]) + 1 for x in ints))
    regrid = filled < 0.8 or len(union) > max_points
    if regrid:
        if filled < 0.8:
            notes.append(
                "Runs logged at different steps, so they are compared at shared steps. In a live "
                "sweep, report at the same steps in every run or Optuna will not compare them."
            )
        top = max(x[-1] for x in ints)
        first = max(1, int(np.median([x[0] for x in ints])))
        n_grid = min(max_points, int(np.median([len(x) for x in ints])), max(int(top - first), 1))
        if filled >= 0.8:
            pick = np.unique(np.linspace(0, len(union) - 1, max_points).round().astype(int))
            grid = union[pick]
        else:
            grid = np.unique(np.linspace(first, top, max(n_grid, 2)).round().astype(np.int64))
    else:
        grid = union

    n, t = len(known), len(grid)
    values = np.full((n, t), np.nan)
    reported = np.zeros((n, t), bool)
    raw_cost = np.zeros((n, t))
    have_seconds = all(r.seconds is not None and np.isfinite(r.seconds).all() for r in known)
    for i, (r, s) in enumerate(zip(known, ints, strict=True)):
        if regrid:
            # The run's last report sits on the first grid step at or after it.
            stop = min(int(np.searchsorted(grid, s[-1])), t - 1)
            at = np.searchsorted(s, grid[: stop + 1], side="right") - 1
            cols = np.flatnonzero(at >= 0)
            at = at[cols]
            at[-1] = len(s) - 1
        else:
            cols = np.searchsorted(grid, s)
            at = np.arange(len(s))
        values[i, cols] = r.values[at]
        reported[i, cols] = True
        x = r.seconds if have_seconds and r.seconds is not None else s.astype(float)
        raw_cost[i, cols] = x[at]
        # Carry forward so that every column holds the compute used so far.
        raw_cost[i] = np.maximum.accumulate(raw_cost[i])
    if not have_seconds:
        # Steps that start at 0 would make the first report free. Give it one report's worth.
        gap = float(np.median(np.diff(grid))) if t > 1 else 1.0
        raw_cost += gap if grid[0] == 0 else 0.0
    return Sweep(
        [r.name for r in known],
        grid,
        values,
        reported,
        raw_cost,
        np.array([r.status == FAILED for r in known]),
        mode,
        metric,
        "seconds" if have_seconds else "steps",
        dropped,
        notes,
    )
