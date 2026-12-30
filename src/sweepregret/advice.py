"""Which rule to use next time, and how sure one past sweep can make you.

Replaying a hundred rules on one sweep and taking the best-looking one flatters that rule: in
the public sweeps used to design this, rules picked that way cost about 2.7 times what they
were meant to. So each rule's cost on your sweep is averaged with its cost on
public sweeps (record.json), and the pick must stay under half of the allowed cost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np

from .curves import Sweep
from .replay import draw_next, draw_orders, fewer_runs, replay
from .rules import FULL, OPTUNA_DEFAULT, Rule, grid

RECORD_RUNS = 80  # the public record weighs as much as this many of your runs
MARGIN = 0.5  # aim for this share of the allowed cost
ALLOWED = 0.10  # allowed cost: what leaving out this share of runs at random would cost
MIN_RUNS = 16


@lru_cache(maxsize=1)
def record() -> dict[str, dict[str, float]]:
    text = resources.files("sweepregret").joinpath("record.json").read_text()
    return {k: json.loads(text)[k] for k in ("cost", "killed")}


@dataclass
class Row:
    rule: Rule
    key: str | None
    saved: float  # share of compute, in a new sweep of the planned size
    speedup: float
    killed: float  # chance that you do not end up with the best run, combined like cost
    regret: float  # mean loss in the metric's units
    here: float  # regret on your sweep / allowed regret
    public: float | None  # the same on public sweeps
    cost: float  # the two combined; 1 is the allowed cost
    safe: bool = False
    dull: float = 0.0  # regret of saving as much by running fewer configurations
    this_sweep: float | None = None  # chance of missing your best run, had all your runs used it
    loss: float = 0.0  # cost in the metric's units
    saved_low: float = 0.0  # 8 of 10 new sweeps save between these two
    saved_high: float = 0.0
    saved_half: float = 0.0  # share saved in the half-size replays; the pick goes by this


@dataclass
class Advice:
    rows: list[Row]
    pick: Row
    default: Row  # Optuna's MedianPruner as it comes
    yours: Row | None
    allowed: float  # regret in the metric's units
    n: int
    winners: int  # how many different runs were ever the best in a replay
    slow_starters: float  # chance that the best run was in the worse half a fifth of the way in
    best_run: str
    best_score: float
    notes: list[str] = field(default_factory=list)


def _slow_starters(sweep: Sweep, best: np.ndarray, orders: np.ndarray) -> float:
    col = max(0, round(0.2 * (len(sweep.steps) - 1)))
    x = sweep.score_at("best")[:, col]
    x = np.where(np.isnan(x), np.inf, x)
    return float(np.mean(x[best] > np.median(x[orders], axis=1)))


def advise(
    sweep: Sweep,
    workers: int = 4,
    tolerance: float | None = None,
    keep: str = "best",
    rule: Rule | None = None,
    next_runs: int | None = None,
    replays: int = 300,
    seed: int = 0,
    public: dict[str, dict[str, float]] | None = None,
) -> Advice:
    """Judge every candidate on random half-size versions of the sweep.

    Half-size, because then different runs get to be the best one. Replaying all runs would
    show one winner over and over and look far more certain than it is.
    """
    final = sweep.final(keep)
    usable = int(np.isfinite(final).sum())
    if usable < MIN_RUNS:
        why = (
            f" {sweep.dropped} others ended early and were left out: a sweep that was already "
            "pruned cannot show what pruning costs. If they did end as planned, use "
            "--short-runs finished."
            if sweep.dropped
            else ""
        )
        raise ValueError(f"only {usable} runs have a result; at least {MIN_RUNS} are needed.{why}")
    public = record() if public is None else public
    named = grid(sweep.steps)
    keys: list[str | None] = list(named)
    todo = list(named.values())
    for extra in (OPTUNA_DEFAULT, rule):
        if extra is not None and extra not in todo:
            keys.append(None)
            todo.append(extra)
    orders = draw_orders(sweep.n, max(sweep.n // 2, 8), replays, seed)
    finite = np.isfinite(np.where(orders >= 0, final[orders], np.nan)).any(1)
    orders = orders[finite]
    o = replay(sweep, todo, orders, workers, keep, seed)
    # Savings grow with the size of the sweep, because a rule waits for its first finished runs.
    # They do not depend on who wins, so they are measured at the size you plan.
    if next_runs is not None and next_runs < 2:
        raise ValueError("the next sweep needs at least 2 runs")
    later = replay(
        sweep,
        todo,
        draw_next(sweep.n, next_runs or sweep.n, replays, seed + 2),
        workers,
        keep,
        seed,
    )
    regret = o.regret.copy()
    # A replay in which nothing survived at all loses everything there was to lose.
    worst = np.nanmax(final) - np.nanmin(final)
    regret[np.isnan(regret)] = worst
    allowed = float(fewer_runs(final, orders, np.array([ALLOWED]))[0])
    if tolerance is not None:
        if not tolerance > 0:
            raise ValueError("tolerance must be above 0")
        allowed = tolerance
    if allowed <= 0:
        raise ValueError("every run ends with the same score, so there is nothing to choose")
    weight = usable / (usable + RECORD_RUNS)
    mean = regret.mean(1)
    dull = fewer_runs(final, orders, later.saved.mean(1))
    rows = []
    for r, (key, x) in enumerate(zip(keys, todo, strict=True)):
        here = float(mean[r] / allowed)
        # The record is in units of the default allowance. It says nothing about your own.
        seen = public["cost"].get(key) if key and tolerance is None else None
        cost = here if seen is None else weight * here + (1 - weight) * seen
        killed = float(((o.regret[r] > 0) | np.isnan(o.regret[r])).mean())
        if key in public["killed"]:
            killed = weight * killed + (1 - weight) * public["killed"][key]
        if x == FULL:
            cost = 0.0
        rows.append(
            Row(
                x,
                key,
                float(later.saved[r].mean()),
                float(np.nanmedian(later.speedup[r])),
                killed,
                float(mean[r]),
                here,
                seen,
                float(cost),
                bool(cost <= MARGIN) and (key is not None),
                float(dull[r]),
            )
        )
    for row, half in zip(rows, o.saved.mean(1), strict=True):
        row.saved_half = float(half)
    pick = max((r for r in rows if r.safe), key=lambda r: r.saved_half)
    spread = np.quantile(later.saved, [0.1, 0.9], axis=1)
    for r, row in enumerate(rows):
        row.loss = row.cost * allowed
        row.saved_low, row.saved_high = float(spread[0, r]), float(spread[1, r])
    b = int(np.nanargmin(final))
    # The same sweep again, all of it, in many arrival orders. A description, not a forecast.
    shown = {id(r): r for r in (pick, rows[todo.index(OPTUNA_DEFAULT)])}
    if rule is not None:
        shown[id(rows[todo.index(rule)])] = rows[todo.index(rule)]
    some = list(shown.values())
    again = replay(
        sweep, [r.rule for r in some], draw_orders(sweep.n, sweep.n, 200, seed), workers, keep, seed
    )
    for row, missed in zip(some, (again.regret > 0) | np.isnan(again.regret), strict=True):
        row.this_sweep = float(missed.mean())
    sign = 1.0 if sweep.mode == "min" else -1.0
    advice = Advice(
        rows,
        pick,
        rows[todo.index(OPTUNA_DEFAULT)],
        rows[todo.index(rule)] if rule is not None else None,
        allowed,
        usable,
        len(np.unique(o.best)),
        _slow_starters(sweep, o.best, orders),
        sweep.names[b],
        sign * float(final[b]),
        list(sweep.notes),
    )
    if len(sweep.steps) < 8:
        advice.notes.append(
            f"Runs report only {len(sweep.steps)} times, which leaves rules little to act on. "
            "Evaluate more often."
        )
    if usable < 40:
        advice.notes.append(
            f"{usable} runs are few. The pick leans mostly on public sweeps, not on yours."
        )
    if tolerance is not None:
        advice.notes.append(
            "With your own tolerance the pick rests on your sweep alone, without the public record."
        )
    if advice.slow_starters > 0.2:
        advice.notes.append(
            f"Slow starters win here: in {advice.slow_starters:.0%} of replays the best run was in "
            "the worse half a fifth of the way through. Be careful with any early check."
        )
    if pick.rule == FULL:
        advice.notes.append("No rule tried here is safe enough. Run everything in full.")
    return advice
