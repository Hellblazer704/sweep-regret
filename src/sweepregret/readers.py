"""Read runs from the places people log to."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .curves import FAILED, FINISHED, STOPPED, Run

RUN_COLUMNS = ("run", "run_id", "run_name", "trial", "trial_id", "trial_number", "name", "id")
STEP_COLUMNS = ("step", "epoch", "global_step", "_step", "iteration", "training_iteration")
TIME_COLUMNS = ("seconds", "runtime", "_runtime", "time_total_s", "elapsed")
STATUS = {
    "finished": FINISHED,
    "complete": FINISHED,
    "completed": FINISHED,
    "done": FINISHED,
    "success": FINISHED,
    "terminated": FINISHED,
    "pruned": STOPPED,
    "stopped": STOPPED,
    "running": STOPPED,
    "killed": STOPPED,
    "preempted": STOPPED,
    "failed": FAILED,
    "fail": FAILED,
    "crashed": FAILED,
    "diverged": FAILED,
    "error": FAILED,
}


def _status(text: object) -> str:
    key = str(text).strip().lower()
    if key not in STATUS:
        raise ValueError(f"unknown run status {text!r}; known: {', '.join(sorted(STATUS))}")
    return STATUS[key]


def _pick(columns: list[str], wanted: str | None, usual: tuple[str, ...], what: str) -> str:
    if wanted is not None:
        if wanted not in columns:
            raise ValueError(f"no column {wanted!r}. The file has: {', '.join(columns[:20])}")
        return wanted
    low = {c.lower(): c for c in columns}
    for name in usual:
        if name in low:
            return low[name]
    raise ValueError(
        f"cannot tell which column holds the {what}. The file has: {', '.join(columns[:20])}"
    )


def mark_short_runs(runs: list[Run], as_status: str = STOPPED) -> int:
    """A run that ends before the longest ones is suspect, whatever the log calls it.

    One that ends in NaN diverged. Any other was probably stopped by someone, and is marked
    `as_status`. Returns how many were marked.

    The full length is that of the second-longest run, so one odd run does not set it. The most
    common length would not do: in a sweep that was pruned, most runs end at the first check.
    A run may miss it by one report, or by less than its own reporting interval.
    """
    logged = [np.unique(r.steps[np.isfinite(r.steps)]) for r in runs]
    ends = sorted(x[-1] for x in logged if len(x))
    if not ends:
        return 0
    full = ends[-2] if len(ends) > 2 else ends[-1]
    gaps = [float(np.median(np.diff(x))) if len(x) > 1 else np.nan for x in logged]
    usual = float(np.nanmedian(gaps)) if np.isfinite(gaps).any() else 0.0
    marked = 0
    for r, x, gap in zip(runs, logged, gaps, strict=True):
        if not len(x) or r.status != FINISHED:
            continue
        if not np.isfinite(r.values[-1]):
            r.status = FAILED
        elif x[-1] + 1.5 * (gap if np.isfinite(gap) else usual) < full:
            r.status = as_status
            marked += 1
    return marked


def read_csv(
    path: str | Path,
    metric: str | None = None,
    run: str | None = None,
    step: str | None = None,
    seconds: str | None = None,
    status: str | None = None,
    short_runs: str = STOPPED,
) -> tuple[list[Run], str]:
    """One row per report, or the chart export of Weights & Biases (one column per run).

    Also returns the metric's name, for when it was found rather than given."""
    path = Path(path)
    d = pd.read_parquet(path) if path.suffix in (".parquet", ".pq") else pd.read_csv(path)
    cols = [str(c) for c in d.columns]
    d.columns = pd.Index(cols)
    wide = [c for c in cols if " - " in c and not c.endswith(("__MIN", "__MAX"))]
    if wide and run is None:
        step_col = _pick(cols, step, STEP_COLUMNS, "step")
        wide = [c for c in wide if c.rsplit(" - ", 1)[1] not in STEP_COLUMNS]
        if metric is not None:
            wide = [c for c in wide if c.rsplit(" - ", 1)[1] == metric]
            if not wide:
                raise ValueError(f"no column ends in ' - {metric}'")
        if len({c.rsplit(" - ", 1)[1] for c in wide}) > 1:
            raise ValueError("the export holds several metrics; choose one with --metric")
        runs = []
        for c in wide:
            x = pd.to_numeric(d[c], errors="coerce")
            ok = d[c].notna()
            runs.append(
                Run(
                    c.rsplit(" - ", 1)[0],
                    d.loc[ok, step_col].to_numpy(float),
                    x[ok].to_numpy(float),
                )
            )
        mark_short_runs(runs, short_runs)
        return runs, wide[0].rsplit(" - ", 1)[1]
    run_col = _pick(cols, run, RUN_COLUMNS, "run (--run)")
    step_col = _pick(cols, step, STEP_COLUMNS, "step (--step)")
    if metric is None:
        known = (run_col, step_col, seconds, status, *TIME_COLUMNS, "status", "state")
        left = [c for c in cols if c not in known and pd.api.types.is_numeric_dtype(d[c])]
        if not left:
            raise ValueError("no numeric metric column found. Is there text in the metric column?")
        if len(left) != 1:
            raise ValueError(f"choose the metric with --metric. Numeric columns: {', '.join(left)}")
        metric = left[0]
    metric = _pick(cols, metric, (), "metric")
    if seconds is not None:
        _pick(cols, seconds, (), "time")
    if status is None:
        status = next((c for c in cols if c.lower() in ("status", "state")), None)
    elif status not in cols:
        raise ValueError(f"no column {status!r}")
    runs = []
    # A row without this metric (a training-loss row, say) is not a report of it. The text
    # "NaN" is one, but pandas reads both alike, so blanks count as NaN only at a run's end.
    for name, g in d.groupby(run_col, sort=False):
        v: np.ndarray = pd.to_numeric(g[metric], errors="coerce").to_numpy(float)
        s = pd.to_numeric(g[step_col], errors="coerce").to_numpy(float)
        good: np.ndarray = np.isfinite(v)
        if len(good) and status is None and good.any() and not good[-1]:
            tail = len(good) - 1 - int(np.flatnonzero(good)[-1])
            gaps = np.diff(np.flatnonzero(good))
            if tail > (gaps.max() if len(gaps) else 1):
                good[-1] = True
        t = None if seconds is None else g[seconds].to_numpy(float)[good]
        runs.append(
            Run(str(name), s[good], v[good], t, _status(g[status].iloc[-1]) if status else FINISHED)
        )
    mark_short_runs(runs, short_runs)
    return runs, metric


def read_tensorboard(root: str | Path, metric: str | None, short_runs: str = STOPPED) -> list[Run]:
    """Every folder under `root` with event files is a run; `metric` is a scalar tag."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as err:
        raise RuntimeError("reading event files needs: pip install tensorboard") from err
    root = Path(root)
    folders = sorted({p.parent for p in root.rglob("*tfevents*")})
    if not folders:
        raise ValueError(f"no TensorBoard event files under {root}")
    runs, tags = [], set()
    for folder in folders:
        acc = EventAccumulator(str(folder), size_guidance={"scalars": 0, "tensors": 0})
        acc.Reload()
        found = acc.Tags()
        tags |= set(found["scalars"]) | set(found["tensors"])
        if metric in found["scalars"]:
            e = [(x.step, x.value, x.wall_time) for x in acc.Scalars(metric)]
        elif metric in found["tensors"]:
            from tensorboard.util import tensor_util

            e = [
                (x.step, float(tensor_util.make_ndarray(x.tensor_proto)), x.wall_time)
                for x in acc.Tensors(metric)
            ]
        else:
            continue
        a = np.array(e, float)
        # Wall-clock gaps include pauses and restarts, so compute is counted in steps.
        runs.append(Run(str(folder.relative_to(root)), a[:, 0], a[:, 1]))
    if not runs:
        raise ValueError(
            f"no run has the tag {metric!r}. Tags found: {', '.join(sorted(tags)[:20])}"
        )
    mark_short_runs(runs, short_runs)
    return runs


def read_optuna(storage: str, study: str | None = None) -> tuple[list[Run], str]:
    """Runs and direction of an Optuna study that called trial.report()."""
    try:
        import optuna
    except ImportError as err:
        raise RuntimeError("reading a study needs: pip install optuna") from err
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    if "://" not in storage and not Path(storage).exists():
        raise ValueError(f"no file {storage}")
    store: object = storage
    if "://" not in storage:
        if Path(storage).read_bytes()[:15] == b"SQLite format 3":
            store = f"sqlite:///{storage}"
        else:
            store = optuna.storages.JournalStorage(
                optuna.storages.journal.JournalFileBackend(storage)  # type: ignore[attr-defined]
            )
    names = optuna.get_all_study_names(store)  # type: ignore[arg-type]
    if study is None:
        if len(names) != 1:
            raise ValueError(f"choose a study with --study: {', '.join(names)}")
        study = names[0]
    if study not in names:
        raise ValueError(f"no study {study!r}; found: {', '.join(names)}")
    s = optuna.load_study(study_name=study, storage=store)  # type: ignore[arg-type]
    if len(s.directions) != 1:
        raise ValueError("studies with several objectives cannot be pruned in Optuna")
    states = {"COMPLETE": FINISHED, "FAIL": FAILED}
    runs = [
        Run(
            str(t.number),
            np.array(sorted(t.intermediate_values), float),
            np.array([t.intermediate_values[k] for k in sorted(t.intermediate_values)], float),
            None,
            states.get(t.state.name, STOPPED),
        )
        for t in s.trials
        if t.intermediate_values
    ]
    if not runs:
        raise ValueError(f"study {study!r} has no reported values (trial.report was never called)")
    return runs, "max" if s.direction.name == "MAXIMIZE" else "min"


def read_mlflow(
    path: str | Path, metric: str, experiment: str | None = None, short_runs: str = STOPPED
) -> list[Run]:
    """Read MLflow's SQLite file directly, so MLflow need not be installed."""
    if not Path(path).is_file():
        raise ValueError(f"no file {path}")
    with closing(sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT m.run_uuid, r.name, r.status, m.step, m.value, m.is_nan FROM metrics m "
            "JOIN runs r ON r.run_uuid = m.run_uuid "
            "JOIN experiments e ON e.experiment_id = r.experiment_id "
            "WHERE m.key = ? AND r.lifecycle_stage = 'active' AND (? IS NULL OR e.name = ?) "
            "ORDER BY m.run_uuid, m.step, m.timestamp",
            (metric, experiment, experiment),
        ).fetchall()
        if not rows:
            keys = [k for (k,) in db.execute("SELECT DISTINCT key FROM metrics LIMIT 20")]
            raise ValueError(f"no values for {metric!r}. Metrics found: {', '.join(keys)}")
    d = pd.DataFrame(rows, columns=["id", "name", "status", "step", "value", "nan"])
    d.loc[d.nan == 1, "value"] = np.nan
    runs = [
        Run(
            f"{g.name.iloc[0] or 'run'} ({str(k)[:8]})",
            g.step.to_numpy(float),
            g.value.to_numpy(float),
            None,
            _status(g.status.iloc[0]),
        )
        for k, g in d.groupby("id", sort=False)
    ]
    for r in runs:
        # An exception ends an MLflow run as FAILED, and a pruned trial is an exception. Unless
        # the metric itself broke, nobody knows how the run would have ended.
        if r.status == FAILED and np.isfinite(r.values[-1]):
            r.status = STOPPED
    mark_short_runs(runs, short_runs)
    return runs
