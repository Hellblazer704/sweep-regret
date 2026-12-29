"""Build src/sweepregret/record.json: what each rule costs on the design half of the public
sweeps, in units of "leaving out one run in ten at random". Also used, with one family of
tasks left out at a time, by design.py."""

import json
import pickle
from pathlib import Path

import numpy as np

from data import PD1_DEV, ROOT, lcbench, lcbench_names, pd1
from sweepregret.advice import ALLOWED
from sweepregret.replay import draw_orders, fewer_runs, replay
from sweepregret.rules import grid

RUNS, REPLAYS, WORKERS = 80, 400, 4


def dev_tasks():
    return PD1_DEV + ["lcbench:" + n for n in lcbench_names()[0]]


def load(task):
    return lcbench(task[8:]) if task.startswith("lcbench:") else pd1(task)


def truth(sweep, seed=0, runs=RUNS, workers=WORKERS):
    """Cost, saving and kill rate of every rule in fresh sweeps drawn from thousands of runs."""
    g = grid(sweep.steps)
    o = replay(sweep, list(g.values()), draw_orders(sweep.n, runs, REPLAYS, seed), workers)
    unit = fewer_runs(o.full_scores, o.orders, np.array([ALLOWED]))[0]
    return {
        "keys": list(g),
        "cost": o.regret.mean(1) / unit,
        "saved": o.saved.mean(1),
        "killed": (o.pick != o.best).mean(1),
        "regret": o.regret.mean(1),
        "unit": unit,
    }


if __name__ == "__main__":
    out = {t: truth(load(t)) for t in dev_tasks()}
    (ROOT / "dev_truth.pkl").write_bytes(pickle.dumps(out))
    keys = next(iter(out.values()))["keys"]
    cost = np.mean([v["cost"] for v in out.values()], axis=0)
    killed = np.mean([v["killed"] for v in out.values()], axis=0)
    text = {
        "about": "Mean cost of each rule on 19 public sweeps, in units of leaving out one run in "
        "ten at random. Computed from PD1 (Wang et al., CC BY 4.0) and LCBench (Zimmer et al.) by "
        "bench/record.py with 80 runs per sweep and 4 workers.",
        "tasks": list(out),
        "cost": {k: round(float(c), 4) for k, c in zip(keys, cost, strict=True)},
        "killed": {k: round(float(c), 4) for k, c in zip(keys, killed, strict=True)},
    }
    path = Path(__file__).resolve().parent.parent / "src/sweepregret/record.json"
    path.write_text(json.dumps(text, indent=1) + "\n")
    print(f"{len(out)} tasks, {len(keys)} rules")
