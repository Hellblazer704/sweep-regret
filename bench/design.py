"""Try the advice on the design half: 80-run histories, scored on runs they did not contain.
Whatever is scored is never in the public record used for it (its whole dataset is left out)."""

import pickle
import sys

import numpy as np

from sweepregret.advice import advise

from data import ROOT
from record import dev_tasks, load, truth


def family(task):
    return task if task.startswith("lcbench:") else task.split("-")[0]


def score(tasks, runs, histories=6, public=None, workers=4, seed=5):
    dev = pickle.loads((ROOT / "dev_truth.pkl").read_bytes())
    rows = []
    for task in tasks:
        others = [v for t, v in dev.items() if family(t) != family(task)]
        keys = others[0]["keys"]
        record = public or {
            what: dict(zip(keys, np.mean([v[what] for v in others], axis=0), strict=True))
            for what in ("cost", "killed")
        }
        sweep = load(task)
        p = np.random.default_rng(seed).permutation(sweep.n)
        rest = truth(sweep.subset(p[runs * histories :]), 1, runs, workers)
        at = {k: i for i, k in enumerate(rest["keys"])}
        fixed = at[
            max(
                (k for k in keys if record["cost"][k] <= 0.5),
                key=lambda k: np.mean([v["saved"][at[k]] for v in others]),
            )
        ]
        for h in range(histories):
            past = sweep.subset(p[runs * h : runs * (h + 1)])
            a = advise(past, workers=workers, public=record, replays=200, seed=h)
            named = [r for r in a.rows if r.key]
            b = max((r for r in named if r.here <= 1), key=lambda r: r.saved_half)
            for how, k, said in (
                ("advice", at[a.pick.key], a.pick),
                ("best on your sweep", at[b.key], b),
                ("one fixed rule", fixed, None),
                ("Optuna default", at["pct-50-5-0"], a.default),
                ("Optuna halving default", at["halving-4-0"], None),
            ):
                rows.append(
                    (
                        task,
                        h,
                        how,
                        rest["keys"][k],
                        rest["saved"][k],
                        rest["cost"][k],
                        rest["killed"][k],
                        rest["regret"][k],
                        rest["unit"],
                        said.saved if said else np.nan,
                        said.cost if said else np.nan,
                        said.killed if said else np.nan,
                        said.regret if said else np.nan,
                    )
                )
    return rows


COLS = "task history method rule saved cost killed regret unit said_saved said_cost said_killed said_regret".split()


def table(rows):
    import pandas as pd

    d = pd.DataFrame(rows, columns=COLS)
    g = d.groupby("method", sort=False)
    t = g.agg(
        saved=("saved", "mean"),
        cost=("cost", "mean"),
        worst=("cost", "max"),
        killed=("killed", "mean"),
    )
    t["cost p90"] = g.cost.quantile(0.9)
    t["over"] = g.cost.apply(lambda c: (c > 1).mean())
    t["saved miss"] = g.apply(lambda x: (x.said_saved - x.saved).abs().mean(), include_groups=False)
    t["said killed"] = g.said_killed.mean()
    t["said cost"] = g.said_cost.mean()
    return d, t.round(3)


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    d, t = table(score(dev_tasks(), runs, histories=4, workers=workers))
    print(f"history of {runs} runs, {workers} workers\n{t.to_string()}")
    print(d[d.method == "advice"].rule.value_counts().head(8).to_string())
