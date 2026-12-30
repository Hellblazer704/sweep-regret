"""Run rules over many re-drawn versions of a sweep and add up what happened."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kernel
from .curves import Sweep
from .rules import Rule


def draw_next(n: int, runs: int, replays: int, seed: int) -> np.ndarray:
    """`replays` new sweeps of `runs` runs, each run drawn at random from the n we have."""
    return np.random.default_rng(seed).integers(0, n, (replays, runs)).astype(np.int64)


@dataclass
class Outcomes:
    """One row per rule, one column per replay."""

    rules: list[Rule]
    saved: np.ndarray  # share of the full sweep's compute that was not spent
    speedup: np.ndarray  # full wall-clock time / wall-clock time with the rule
    regret: np.ndarray  # score you got minus the best score in that replay; 0 or more
    pick: np.ndarray  # run you ended up with
    best: np.ndarray  # best run in each replay
    full_scores: np.ndarray  # final score of every run in the sweep
    orders: np.ndarray


def draw_orders(n: int, runs: int, replays: int, seed: int) -> np.ndarray:
    """`replays` random selections of `runs` out of n runs, in random order."""
    g = np.random.default_rng(seed)
    return np.array([g.permutation(n)[:runs] for _ in range(replays)], np.int64)


def replay(
    sweep: Sweep,
    rules: list[Rule],
    orders: np.ndarray,
    workers: int = 4,
    keep: str = "best",
    seed: int = 0,
) -> Outcomes:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    g = np.random.default_rng(seed + 1)
    brackets = np.zeros((len(rules), *orders.shape), np.int64)
    for r, rule in enumerate(rules):
        if rule.hyperband_max:
            shares = rule.bracket_shares()
            brackets[r] = g.choice(len(shares), size=orders.shape, p=shares)
    score = sweep.score_at(keep)
    used, wall, pick, got = kernel.play_many(
        sweep.losses(),
        sweep.reported,
        sweep.length,
        sweep.cost,
        sweep.failed,
        sweep.steps,
        score,
        orders,
        workers,
        np.array([r.kind for r in rules]),
        np.array([r.params for r in rules], float),
        brackets,
    )
    final = sweep.final(keep)
    total = np.where(sweep.length > 0, sweep.cost[np.arange(sweep.n), sweep.length - 1], 0.0)
    here = np.where(orders >= 0, final[orders], np.nan)
    here = np.where(np.isnan(here), np.inf, here)
    best = orders[np.arange(len(orders)), here.argmin(1)]
    full_used = np.where(orders >= 0, total[orders], 0.0).sum(1)
    # Wall-clock time of the full sweep: the same workers, taking runs in the same order.
    full_wall = np.empty(len(orders))
    for o, order in enumerate(orders):
        free = np.zeros(workers)
        for i in order[order >= 0]:
            free[free.argmin()] += total[i]
        full_wall[o] = free.max()
    with np.errstate(invalid="ignore", divide="ignore"):
        speedup = full_wall / wall
    return Outcomes(
        rules,
        1 - used / full_used,
        speedup,
        np.maximum(got - here.min(1), 0.0),
        pick,
        best,
        final,
        orders,
    )


def fewer_runs(final: np.ndarray, orders: np.ndarray, saved: np.ndarray) -> np.ndarray:
    """Expected regret of the dullest way to save: leave out that share of runs at random.

    Leaving each run out with probability s, the k-th best is what you keep with probability
    (1-s) s^(k-1). Exact, so there is no extra sampling noise. One value per share in `saved`.
    """
    here = np.where(orders >= 0, final[orders], np.nan)
    here = np.sort(here, axis=1)  # NaN last
    ok = ~np.isnan(here)
    k = np.arange(here.shape[1])
    out = np.empty(len(saved))
    for a, s in enumerate(np.clip(saved, 0.0, 0.999)):
        w = np.where(ok, (1 - s) * s**k, 0.0)
        w /= w.sum(1, keepdims=True)
        out[a] = np.mean((w * np.where(ok, here, 0.0)).sum(1) - here[:, 0])
    return out
