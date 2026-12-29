import sqlite3

import numpy as np
import pytest

from sweepregret import readers
from sweepregret.curves import FAILED, FINISHED, STOPPED, Run, build


def by_name(runs):
    return {r.name: r for r in runs}


def test_long_csv_finds_columns_and_marks_runs(tmp_path):
    f = tmp_path / "a.csv"
    rows = ["run,epoch,val_loss"]
    for name, end in (("a", 10), ("b", 10), ("short", 4), ("bad", 6)):
        rows += [f"{name},{e},{1 / e}" for e in range(1, end + 1)]
    rows += ["bad,7,", "bad,8,"]
    f.write_text("\n".join(rows))
    runs, metric = readers.read_csv(f)
    assert metric == "val_loss"
    got = {k: r.status for k, r in by_name(runs).items()}
    assert got == {"a": FINISHED, "b": FINISHED, "short": STOPPED, "bad": FAILED}


def test_rows_of_another_metric_are_not_reports(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("run,step,val,train\na,1,,3\na,2,0.5,\na,3,,2\na,4,0.4,\na,5,,1\n")
    (r,), _ = readers.read_csv(f, "val")
    assert r.steps.tolist() == [2, 4]
    assert r.status == FINISHED


def test_status_and_seconds_columns(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text(
        "trial,step,acc,t,state\n0,1,.5,10,PRUNED\n1,1,.6,20,COMPLETE\n1,2,.7,41,COMPLETE\n"
    )
    runs, _ = readers.read_csv(f, "acc", seconds="t")
    assert [r.status for r in runs] == [STOPPED, FINISHED]
    s = build(runs, "max")
    assert s.dropped == 1
    assert s.cost_unit == "seconds"
    assert s.cost.tolist() == [[20, 41]]


def test_weights_and_biases_export(tmp_path):
    f = tmp_path / "w.csv"
    f.write_text(
        '"Step","sage-1 - val/loss","sage-1 - val/loss__MIN","sage-1 - val/loss__MAX",'
        '"oak - 2 - val/loss","oak - 2 - val/loss__MIN","oak - 2 - val/loss__MAX"\n'
        "0,1.0,1,1,2.0,2,2\n1,0.5,1,1,,,\n2,0.4,1,1,1.5,2,2\n"
    )
    runs, metric = readers.read_csv(f)
    assert metric == "val/loss"
    r = by_name(runs)
    assert set(r) == {"sage-1", "oak - 2"}
    assert r["oak - 2"].steps.tolist() == [0, 2]


def test_tensorboard(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    for name in ("lr1", "lr2"):
        w = EventFileWriter(str(tmp_path / name))
        for s in range(5):
            v = Summary(value=[Summary.Value(tag="val", simple_value=1 / (s + 1))])
            w.add_event(Event(step=s, summary=v, wall_time=s))
        w.close()
    runs = readers.read_tensorboard(tmp_path, "val")
    assert [r.name for r in runs] == ["lr1", "lr2"]
    assert runs[0].values == pytest.approx([1, 1 / 2, 1 / 3, 1 / 4, 1 / 5])
    with pytest.raises(ValueError, match="Tags found: val"):
        readers.read_tensorboard(tmp_path, "nope")


def test_optuna_study(tmp_path):
    optuna = pytest.importorskip("optuna")
    db = tmp_path / "s.db"
    study = optuna.create_study(
        storage=f"sqlite:///{db}",
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2),
    )

    def objective(t):
        for e in range(6):
            t.report(-t.number * (e + 1), e)
            if t.should_prune():
                raise optuna.TrialPruned
        return 0.0

    study.optimize(objective, n_trials=5)
    runs, mode = readers.read_optuna(str(db))
    assert mode == "max"
    assert [r.status for r in runs] == [FINISHED, FINISHED, STOPPED, STOPPED, STOPPED]
    assert runs[1].values.tolist() == [-1, -2, -3, -4, -5, -6]


def test_mlflow_file(tmp_path):
    f = tmp_path / "mlflow.db"
    db = sqlite3.connect(f)
    db.executescript(
        """
        CREATE TABLE experiments(experiment_id INTEGER, name TEXT);
        CREATE TABLE runs(run_uuid TEXT, name TEXT, status TEXT, lifecycle_stage TEXT, experiment_id INTEGER);
        CREATE TABLE metrics(key TEXT, value REAL, timestamp INTEGER, run_uuid TEXT, step INTEGER, is_nan INTEGER);
        INSERT INTO experiments VALUES (1, 'x');
        INSERT INTO runs VALUES ('aaaaaaaaaa','one','FINISHED','active',1),('bbbbbbbbbb','two','KILLED','active',1),
          ('cccccccccc','gone','FINISHED','deleted',1);
        INSERT INTO metrics VALUES ('l',3,1,'aaaaaaaaaa',1,0),('l',0,1,'aaaaaaaaaa',2,1),('l',9,1,'bbbbbbbbbb',1,0),
          ('l',9,1,'cccccccccc',1,0);
        """
    )
    db.commit()
    db.close()
    runs = readers.read_mlflow(f, "l")
    assert [(r.name, r.status) for r in runs] == [
        ("one (aaaaaaaa)", FINISHED),
        ("two (bbbbbbbb)", STOPPED),
    ]
    assert np.isnan(runs[0].values[1])


def test_restart_keeps_the_later_line():
    s = build([Run("a", np.array([1, 2, 3, 2, 3]), np.array([5, 4, 3, 40, 30.0]))])
    assert s.values.tolist() == [[5, 40, 30]]


def test_runs_that_log_at_different_steps_share_a_grid():
    a = Run("a", np.arange(100, 1001, 100), np.arange(10, 0, -1.0))
    b = Run("b", np.arange(70, 981, 70), np.arange(14, 0, -1.0))
    s = build([a, b])
    assert s.notes and "different steps" in s.notes[0]
    assert s.reported.all(1).all() or s.reported[:, 1:].all()
    assert s.final().tolist() == [1, 1]  # nobody loses their last report


def test_many_reports_are_thinned_but_the_end_stays():
    s = build([Run(str(i), np.arange(1, 1001), np.arange(1000, 0, -1.0)) for i in range(3)])
    assert s.values.shape == (3, 100)
    assert s.final().tolist() == [1, 1, 1]


def test_fractional_steps_are_counted():
    s = build([Run("a", np.array([0.5, 1.0, 1.5]), np.ones(3))])
    assert s.steps.tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "runs",
    [
        [],
        [Run("a", np.array([1.0]), np.array([1.0]), None, STOPPED)],
        [Run("a", np.array([-1.0]), np.array([1.0]))],
        [Run("a", np.array([1.0, 2]), np.array([1.0]))],
    ],
)
def test_bad_input_is_refused(runs):
    with pytest.raises(ValueError):
        build(runs)
