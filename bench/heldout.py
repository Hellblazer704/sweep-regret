"""The kept-aside sweeps, scored once with the shipped record. `python bench/heldout.py PART OF`"""

import sys
from pathlib import Path

import pandas as pd

from sweepregret.advice import record

from data import PD1_HELD, lcbench_names
from design import COLS, score, table

OUT = Path(__file__).resolve().parent / "results"
if __name__ == "__main__":
    tasks = PD1_HELD + ["lcbench:" + n for n in lcbench_names()[1]]
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) == 3:
        part, of = int(sys.argv[1]), int(sys.argv[2])
        rows = score(tasks[part::of], 80, histories=4, public=record(), seed=11)
        pd.DataFrame(rows, columns=COLS).to_csv(OUT / f"heldout-{part}.csv", index=False)
    else:
        parts = sorted(OUT.glob("heldout-[0-9].csv"))
        d = pd.concat([pd.read_csv(p) for p in parts])
        d.to_csv(OUT / "heldout.csv", index=False, float_format="%.5g")
        for p in parts:
            p.unlink()
        for name, x in (
            ("all", d),
            ("PD1", d[~d.task.str.startswith("lcb")]),
            ("LCBench", d[d.task.str.startswith("lcb")]),
        ):
            print(f"\n{name}: {x.task.nunique()} sweeps\n{table(x.values.tolist())[1].to_string()}")
