"""Each decision, compared with Optuna's own pruners."""

import binascii

import numpy as np
import optuna
import pytest

from sweepregret import kernel, rules
from sweepregret.curves import Run, build

optuna.logging.set_verbosity(optuna.logging.ERROR)


def random_sweep(seed, n=40, t=30):
    """Curves that cross, with NaN reports, runs of odd length, and failures."""
    g = np.random.default_rng(seed)
    runs = []
    for i in range(n):
        length = t if g.random() < 0.8 else int(g.integers(1, t + 1))
        x = np.arange(1, length + 1)
        y = g.normal(0.5, 0.3) + g.exponential(1.0) * np.exp(-x / g.uniform(2, 20))
        y = y + g.normal(0, 0.05, length)
        y = np.round(y, 2)  # ties
        y[g.random(length) < 0.03] = np.nan
        if g.random() < 0.05:
            y[length // 2 :] = np.nan
        status = "failed" if g.random() < 0.05 else "finished"
        runs.append(Run(str(i), x, y, x * g.uniform(0.5, 2.0), status))
    return build(runs, "min" if seed % 2 else "max")


def optuna_replay(sweep, rule, workers, name):
    """The same asynchronous sweep, driven by a real Optuna study with ask and tell."""
    pruner = eval(rule.optuna())
    study = optuna.create_study(
        direction="minimize" if sweep.mode == "min" else "maximize", pruner=pruner, study_name=name
    )
    n = sweep.n
    last, end = np.zeros(n, int), np.zeros(n, int)
    running = []  # time of next report, worker, run, column, trial, start
    free = [(0.0, w) for w in range(workers)]
    nxt = 0
    while nxt < n or running:
        while free and nxt < n:
            free.sort()
            start, w = free.pop(0)
            running.append([start + sweep.cost[nxt, 0], w, nxt, 0, study.ask(), start])
            nxt += 1
        running.sort(key=lambda r: (r[0], r[1]))
        r = running[0]
        now, w, i, j, trial, start = r
        trial.report(float(sweep.values[i, j]), int(sweep.steps[j]))
        stop = trial.should_prune()
        if stop or j == sweep.length[i] - 1:
            last[i] = j + 1
            if stop:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                end[i] = kernel.STOPPED
            elif sweep.failed[i]:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                end[i] = kernel.FAILED
            else:
                study.tell(trial, 0.0)
            running.pop(0)
            free.append((now, w))
        else:
            r[3] = j + 1
            r[0] = start + sweep.cost[i, j + 1]
    return last, end


def ours(sweep, rule, workers, name):
    shares = np.array([1.0])
    bracket = np.zeros(sweep.n, np.int64)
    if rule.hyperband_max:
        shares = rule.bracket_shares()
        k = len(shares)
        budgets = [int(np.ceil(k * rule.b ** (k - 1 - i) / (k - i))) for i in range(k)]
        for i in range(sweep.n):  # what Optuna does with the study's name
            h = binascii.crc32(f"{name}_{i}".encode()) % sum(budgets)
            bracket[i] = int(np.searchsorted(np.cumsum(budgets), h, side="right"))
        # The kernel sizes its tables from the largest bracket in use.
    last, end = np.zeros(sweep.n, np.int64), np.zeros(sweep.n, np.int64)
    kernel.play(
        sweep.losses(),
        sweep.reported,
        sweep.length,
        sweep.cost,
        sweep.failed,
        sweep.steps,
        np.arange(sweep.n),
        workers,
        rule.kind,
        np.array(rule.params, float),
        bracket,
        last,
        end,
    )
    return last, end


RULES = [
    rules.FULL,
    rules.OPTUNA_DEFAULT,
    rules.percentile(25, 3, 4),
    rules.percentile(75, 10, 9),
    rules.percentile(10, 1, 0),
    rules.halving(1, 4),
    rules.halving(2, 2),
    rules.halving(3, 3, bootstrap=2),
    rules.hyperband(1, 31, 3),
    rules.hyperband(2, 31, 2),
]


@pytest.mark.parametrize("rule", RULES, ids=str)
@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("seed", range(6))
def test_every_run_stops_where_optuna_stops_it(rule, workers, seed):
    sweep = random_sweep(seed)
    assert (sweep.length > 0).all()
    name = f"s{seed}"
    want_last, want_end = optuna_replay(sweep, rule, workers, name)
    last, end = ours(sweep, rule, workers, name)
    np.testing.assert_array_equal(last, want_last)
    np.testing.assert_array_equal(end, want_end)


def test_the_comparison_is_not_empty():
    stopped = sum(
        int((ours(random_sweep(s), r, 4, "s")[1] == 1).sum()) for s in range(6) for r in RULES
    )
    assert stopped > 500
