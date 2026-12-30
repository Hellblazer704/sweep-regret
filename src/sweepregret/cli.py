"""Command line: demo, report, check."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from . import readers, report
from .advice import Advice, advise
from .curves import Sweep, build
from .replay import draw_orders, replay
from .rules import FULL, Rule, parse

log = logging.getLogger("sweepregret")


def load(source: str, a: argparse.Namespace) -> Sweep:
    """Work out what `source` is and read it."""
    mode = a.mode
    path = Path(source)
    if "://" not in source and not path.exists():
        raise ValueError(f"{source} does not exist")
    tables: set[str] = set()
    if path.is_file() and path.read_bytes()[:15] == b"SQLite format 3":
        with closing(sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)) as db:
            tables = {n for (n,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    metric = a.metric
    if "experiments" in tables and "metrics" in tables:
        if metric is None:
            raise ValueError("choose the metric with --metric")
        runs = readers.read_mlflow(path, metric, a.study, a.short_runs)
    elif "://" in source or "trials" in tables or path.suffix in (".journal", ".log"):
        runs, direction = readers.read_optuna(source, a.study)
        mode = mode or direction
        metric = metric or "objective"
    elif path.is_dir():
        if metric is None:
            raise ValueError("choose the scalar tag with --metric")
        runs = readers.read_tensorboard(path, metric, a.short_runs)
    else:
        runs, metric = readers.read_csv(
            path, metric, a.run, a.step, a.seconds, a.status, a.short_runs
        )
    if mode is None:
        raise ValueError("say which way is better: --mode min or --mode max")
    log.info("%s: %d runs", source, len(runs))
    return build(runs, mode, metric or "value")


def demo(path: Path, seed: int = 0) -> None:
    """Made-up curves in which strong regularisation learns slowly and wins."""
    g = np.random.default_rng(seed)
    with path.open("w") as f:
        f.write("run,epoch,val_loss\n")
        for r in range(80):
            speed, quality = g.uniform(2, 14), g.normal(0, 0.05)
            floor = 0.42 - 0.006 * speed + quality
            for t in range(1, 41):
                y = floor + 1.2 * np.exp(-t / speed) + g.normal(0, 0.008)
                f.write(f"run-{r:02d},{t},{y:.4f}\n")


def check(old: Sweep, new: Sweep, a: argparse.Namespace, rule: Rule | None) -> str:
    """What the report on `old` said, against the same rules replayed on `new`."""
    said = advise(old, a.workers, a.tolerance, a.keep, rule, new.n, seed=a.seed)
    rows = report.headline_rows(said)
    orders = draw_orders(new.n, min(new.n, max(old.n // 2, 8)), 300, a.seed)
    todo = [r.rule for _, r in rows]
    was = replay(new, todo, orders, a.workers, a.keep, a.seed)
    every = draw_orders(new.n, new.n, 300, a.seed)
    spent = replay(new, todo, every, a.workers, a.keep, a.seed)
    lines = [f"{'':18}{'compute saved':>18}{'misses the best':>18}{'loss':>18}"]
    lines += [f"{'':18}" + f"{'said':>10}{'was':>8}" * 3]
    for i, (name, r) in enumerate(rows):
        missed = float(((was.regret[i] > 0) | np.isnan(was.regret[i])).mean())
        lines.append(
            f"{name:18}{report.pct(r.saved):>10}{report.pct(float(spent.saved[i].mean())):>8}"
            f"{report.pct(r.killed):>10}{report.pct(missed):>8}"
            f"{report.num(r.loss):>10}{report.num(float(np.nanmean(was.regret[i]))):>8}"
        )
    if new.max_step != old.max_step:
        lines.append(f"\nNote: the last step was {old.max_step} before and is {new.max_step} now.")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sweep-regret",
        description="Would stopping early have killed your best run? Replay your last sweep.",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="write a made-up sweep to try things on")
    d.add_argument("out", type=Path)
    shared = argparse.ArgumentParser(add_help=False)
    s = shared.add_argument_group("reading the logs")
    s.add_argument("--metric", help="column, TensorBoard tag or MLflow metric")
    s.add_argument("--mode", choices=["min", "max"], help="which way is better")
    s.add_argument("--run", help="column that names the run")
    s.add_argument("--step", help="column with the step or epoch")
    s.add_argument("--seconds", help="column with seconds since the run began")
    s.add_argument("--status", help="column with each run's status")
    s.add_argument("--study", help="Optuna study or MLflow experiment")
    s.add_argument(
        "--short-runs",
        choices=["stopped", "finished", "failed"],
        default="stopped",
        help="what runs are that end before the longest (default: stopped, so left out)",
    )
    t = shared.add_argument_group("the question")
    t.add_argument("--rule", help="also judge this rule, e.g. percentile:25:5:10 or halving:3:4")
    t.add_argument("--workers", type=int, default=4, help="runs trained at once (default 4)")
    t.add_argument("--next-runs", type=int, help="runs in your next sweep (default: as many)")
    t.add_argument("--tolerance", type=float, help="acceptable mean loss, in the metric's units")
    t.add_argument(
        "--keep",
        choices=["best", "last"],
        default="best",
        help="a run is worth its best checkpoint (default) or its last value",
    )
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("report", parents=[shared], help="replay stopping rules on a sweep")
    r.add_argument("source", help="CSV, Parquet, TensorBoard folder, Optuna or MLflow database")
    r.add_argument("--html", type=Path)
    r.add_argument("--json", type=Path)
    c = sub.add_parser("check", parents=[shared], help="compare a report with a later sweep")
    c.add_argument("old")
    c.add_argument("new")
    return p


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")
    try:
        if a.command == "demo":
            demo(a.out)
            print(f"Made-up sweep written to {a.out}. Now:")
            print(f"  sweep-regret report {a.out} --mode min --html report.html")
            return 0
        rule = parse(a.rule) if a.rule else None
        if rule == FULL:
            rule = None
        if a.command == "check":
            print(check(load(a.old, a), load(a.new, a), a, rule))
            return 0
        sweep = load(a.source, a)
        said: Advice = advise(sweep, a.workers, a.tolerance, a.keep, rule, a.next_runs, seed=a.seed)
        print(report.text(sweep, said))
        if a.html:
            a.html.write_text(report.as_html(sweep, said), encoding="utf-8")
        if a.json:
            a.json.write_text(report.as_json(sweep, said) + "\n", encoding="utf-8")
        return 0
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as err:
        print(f"sweep-regret: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
