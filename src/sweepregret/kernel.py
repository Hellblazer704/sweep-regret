"""The replay itself: N runs, W workers, one rule, one arrival order.

Everything here works on aligned arrays (see curves.Sweep) with *smaller is better*
values. It is compiled with numba because a report needs about a hundred million of
these decisions. Each decision copies what Optuna 5.1 does, including the parts that look
odd; tests/test_optuna.py compares them one by one.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

FULL, PERCENTILE, HALVING, PATIENCE = 0, 1, 2, 3
FINISHED, STOPPED, FAILED = 0, 1, 2
MAX_RUNGS = 40


@njit(cache=True)
def _insert(row, count, value):
    """Insert into a sorted row that holds `count` values."""
    lo = np.searchsorted(row[:count], value)
    for k in range(count, lo, -1):
        row[k] = row[k - 1]
    row[lo] = value


@njit(cache=True)
def _percentile(row, count, q):
    """np.percentile with linear interpolation, on a sorted row."""
    pos = (count - 1) * q / 100.0
    lo = int(np.floor(pos))
    hi = min(lo + 1, count - 1)
    return row[lo] + (row[hi] - row[lo]) * (pos - lo)


@njit(cache=True)
def play(
    values, reported, length, cost, failed, steps, order, workers, kind, p, bracket, last, end
):
    """Replay one sweep. Fills last[i] (columns seen) and end[i] (how run i ended).

    Returns (compute used, wall-clock time). p is the rule's parameters:
      percentile: keep best p[0] %, p[1] finished runs first, p[2] warm-up step
      halving:    p[0] first check step, p[1] keep one in p[1], p[2] check regardless of
                  rank until this many runs have reached a rung
      patience:   p[0] reports without a gain over p[1], p[2] warm-up step
    """
    n, t = values.shape
    done_sorted = np.empty((t, n)) if kind == PERCENTILE else np.empty((1, 1))
    done_count = np.zeros(t, np.int64)
    finished = 0
    n_brackets = int(bracket.max()) + 1 if kind == HALVING else 1
    rungs = np.empty((n_brackets, MAX_RUNGS, n)) if kind == HALVING else np.empty((1, 1, 1))
    rung_count = np.zeros((n_brackets, MAX_RUNGS), np.int64)
    rung_of = np.zeros(n, np.int64)

    w_run = np.full(workers, -1, np.int64)
    w_col = np.zeros(workers, np.int64)
    w_start = np.zeros(workers)
    w_time = np.zeros(workers)
    best = np.full(workers, np.inf)
    best_at = np.zeros(workers, np.int64)
    seen = np.zeros(workers, np.int64)
    next_run = 0
    used = 0.0
    wall = 0.0

    while True:
        # Give idle workers the next run, earliest-free worker first.
        while next_run < n:
            w = -1
            for k in range(workers):
                if w_run[k] < 0 and (w < 0 or w_time[k] < w_time[w]):
                    w = k
            if w < 0:
                break
            i = order[next_run]
            next_run += 1
            last[i] = 0
            end[i] = FAILED if failed[i] else FINISHED
            if length[i] == 0:
                continue
            w_run[w] = i
            w_start[w] = w_time[w]
            best[w] = np.inf
            best_at[w] = 0
            seen[w] = 0
            j = 0
            while not reported[i, j]:
                j += 1
            w_col[w] = j
            w_time[w] = w_start[w] + cost[i, j]

        w = -1
        for k in range(workers):
            if w_run[k] >= 0 and (w < 0 or w_time[k] < w_time[w]):
                w = k
        if w < 0:
            break
        i = w_run[w]
        j = w_col[w]
        v = values[i, j]
        seen[w] += 1
        if v < best[w] - (p[1] if kind == PATIENCE else 0.0):
            best_at[w] = seen[w]
        if v < best[w]:
            best[w] = v
        step = steps[j]
        stop = False

        if kind == PERCENTILE:
            if finished > 0 and finished >= p[1] and step >= p[2]:
                if best[w] == np.inf:
                    stop = True
                elif done_count[j] > 0:
                    stop = best[w] > _percentile(done_sorted[j], done_count[j], p[0])
        elif kind == HALVING:
            b = bracket[i]
            while True:
                r = rung_of[i]
                if r >= MAX_RUNGS or step < p[0] * p[1] ** (b + r):
                    break
                if np.isnan(v):
                    stop = True
                    break
                c = rung_count[b, r]
                _insert(rungs[b, r], c, v)
                rung_count[b, r] = c + 1
                rung_of[i] = r + 1
                if c + 1 <= p[2]:
                    stop = True
                    break
                idx = max(int((c + 1) // p[1]) - 1, 0)
                if v > rungs[b, r, idx]:
                    stop = True
                    break
        elif kind == PATIENCE:
            stop = step >= p[2] and seen[w] - best_at[w] >= p[0]

        at_end = j == length[i] - 1
        if stop or at_end:
            last[i] = j + 1
            if stop and not (kind == PATIENCE):
                end[i] = STOPPED
            elif not failed[i]:
                finished += 1
                if kind == PERCENTILE:
                    for m in range(length[i]):
                        x = values[i, m]
                        if reported[i, m] and not np.isnan(x):
                            _insert(done_sorted[m], done_count[m], x)
                            done_count[m] += 1
            used += w_time[w] - w_start[w]
            wall = max(wall, w_time[w])
            w_run[w] = -1
        else:
            j += 1
            while not reported[i, j]:
                j += 1
            w_col[w] = j
            w_time[w] = w_start[w] + cost[i, j]
    return used, wall


@njit(parallel=True, cache=True)
def play_many(
    values,
    reported,
    length,
    cost,
    failed,
    steps,
    score_at,
    orders,
    workers,
    kinds,
    params,
    brackets,
):
    """Every rule on every order. orders[o] lists the runs in that replay, padded with -1.

    brackets[o, r, i] is run i's Hyperband bracket. Returns, per (rule, order): compute,
    wall-clock time, the run you end up with (-1 if none), and its score.
    """
    n_rules = len(kinds)
    n_orders = orders.shape[0]
    used = np.zeros((n_rules, n_orders))
    wall = np.zeros((n_rules, n_orders))
    pick = np.full((n_rules, n_orders), -1, np.int64)
    got = np.full((n_rules, n_orders), np.nan)
    for job in prange(n_rules * n_orders):
        r = job // n_orders
        o = job % n_orders
        m = 0
        while m < orders.shape[1] and orders[o, m] >= 0:
            m += 1
        idx = orders[o, :m]
        last = np.zeros(m, np.int64)
        end = np.zeros(m, np.int64)
        u, wl = play(
            values[idx],
            reported[idx],
            length[idx],
            cost[idx],
            failed[idx],
            steps,
            np.arange(m),
            workers,
            kinds[r],
            params[r],
            brackets[r, o, :m],
            last,
            end,
        )
        used[r, o] = u
        wall[r, o] = wl
        # You keep the best finished run. Stopped runs count only if nothing finished.
        b = -1
        for want in (FINISHED, STOPPED):
            for i in range(m):
                if end[i] == want and last[i] > 0:
                    s = score_at[idx[i], last[i] - 1]
                    if not np.isnan(s) and (b < 0 or s < got[r, o]):
                        b = i
                        got[r, o] = s
            if b >= 0:
                break
        if b >= 0:
            pick[r, o] = idx[b]
    return used, wall, pick, got
