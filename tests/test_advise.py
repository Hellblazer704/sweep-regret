import json

import numpy as np
import pytest

from sweepregret import advice as adv
from sweepregret import kernel, report, rules
from sweepregret.cli import demo, main
from sweepregret.curves import Run, build
from sweepregret.readers import read_csv
from sweepregret.replay import draw_orders, fewer_runs, replay


def sweep_of(values, mode="min", status=None):
    v = np.asarray(values, float)
    return build(
        [
            Run(str(i), np.arange(1, len(x) + 1), x, None, (status or {}).get(i, "finished"))
            for i, x in enumerate(v)
        ],
        mode,
    )


@pytest.fixture
def made_up(tmp_path):
    f = tmp_path / "d.csv"
    demo(f)
    return f


def test_a_slow_starter_is_killed_and_counted():
    # Run 3 is worst until the last step and then best.
    v = [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [9, 9, 9, 0]]
    s = sweep_of(v)
    o = replay(s, [rules.FULL, rules.percentile(50, 1, 0)], np.array([[0, 1, 2, 3]]), workers=1)
    assert o.regret[:, 0].tolist() == [0, 1]
    assert o.best[0] == 3 and o.pick[1, 0] == 0
    # Runs 1, 2 and 3 are stopped at their first report: 4 + 1 + 1 + 1 of 16 steps.
    assert o.saved[1, 0] == pytest.approx(9 / 16)


def test_workers_change_what_a_rule_can_know():
    s = sweep_of([[i] * 10 for i in range(8)])
    order = np.arange(8)[None]
    one, many = (replay(s, [rules.percentile(50, 1, 0)], order, w) for w in (1, 8))
    assert one.saved[0, 0] > 0.7
    assert many.saved[0, 0] < 0.1  # all started together, so all but the ends run in full
    assert replay(s, [rules.FULL], order, 4).speedup[0, 0] == pytest.approx(1)


def test_patience_keeps_the_best_checkpoint():
    s = sweep_of([[5, 4, 4, 4, 4, 1]])
    o = replay(s, [rules.patience(2)], np.array([[0]]), 1)
    assert o.regret[0, 0] == 3
    assert o.saved[0, 0] == pytest.approx(2 / 6)


def test_diverged_runs_cost_compute_but_are_never_picked():
    s = sweep_of([[1, 1, 1], [0, 0, np.nan]], status={1: "failed"})
    o = replay(s, [rules.FULL], np.array([[0, 1]]), 1)
    assert o.pick[0, 0] == 0
    assert o.regret[0, 0] == 0


def test_fewer_runs_formula_against_simulation():
    g = np.random.default_rng(0)
    final = g.normal(size=40)
    final[3] = np.nan
    orders = draw_orders(40, 30, 50, 0)
    want = []
    for order in orders:
        x = final[order]
        for _ in range(400):
            keep = g.random(30) > 0.6
            if np.isfinite(x[keep]).any():
                want.append(np.nanmin(x[keep]) - np.nanmin(x))
    assert fewer_runs(final, orders, np.array([0.6]))[0] == pytest.approx(np.mean(want), rel=0.05)


def test_max_and_min_give_the_same_advice(made_up):
    g = np.random.default_rng(1)
    v = np.cumsum(-g.random((40, 20)), 1)
    a, b = adv.advise(sweep_of(v)), adv.advise(sweep_of(-v, "max"))
    assert a.pick.rule == b.pick.rule
    assert [r.cost for r in a.rows] == [r.cost for r in b.rows]
    assert a.best_score == -b.best_score


def test_the_future_does_not_leak():
    """Changing what a run would have done after it was stopped changes no decision."""
    g = np.random.default_rng(2)
    v = np.cumsum(-g.random((30, 20)), 1)
    s = sweep_of(v)
    rule = rules.percentile(50, 3, 2)

    def play(s):
        last, end = np.zeros(s.n, np.int64), np.zeros(s.n, np.int64)
        kernel.play(
            s.losses(),
            s.reported,
            s.length,
            s.cost,
            s.failed,
            s.steps,
            np.arange(s.n),
            3,
            rule.kind,
            np.array(rule.params, float),
            np.zeros(s.n, np.int64),
            last,
            end,
        )
        return last, end

    last, end = play(s)
    assert (end == kernel.STOPPED).sum() > 5
    w = v.copy()
    for i in np.flatnonzero(end == kernel.STOPPED):
        w[i, last[i] :] = g.normal(size=20 - last[i]) * 100
    np.testing.assert_array_equal(play(sweep_of(w))[0], last)


def test_own_tolerance_drops_the_record():
    g = np.random.default_rng(1)
    s = sweep_of(np.cumsum(-g.random((40, 20)), 1))
    strict, loose = (adv.advise(s, tolerance=t) for t in (1e-6, 5.0))
    assert loose.pick.saved > strict.pick.saved
    assert loose.pick.public is None
    with pytest.raises(ValueError, match="above 0"):
        adv.advise(s, tolerance=0)


def test_too_little_to_go_on():
    with pytest.raises(ValueError, match="at least 16"):
        adv.advise(sweep_of(np.random.default_rng(0).random((10, 5))))
    with pytest.raises(ValueError, match="same score"):
        adv.advise(sweep_of(np.ones((20, 5))))


def test_the_record_covers_every_rule():
    names = set(rules.grid(np.arange(1, 101)))
    assert set(adv.record()["cost"]) == names == set(adv.record()["killed"])


@pytest.mark.parametrize(
    "spec", ["none", "percentile:25:5:10", "halving:3:4", "hyperband:2:81:3", "patience:5:0.01:10"]
)
def test_rule_text_round_trips(spec):
    assert rules.parse(spec).spec() == spec


def test_rule_code_builds_the_same_pruner():
    import optuna

    for r in rules.grid(np.arange(1, 51)).values():
        if r.family != "patience":
            a, b = eval(r.optuna(), {"optuna": optuna}), r.pruner()
            assert type(a) is type(b) and vars(a) == vars(b)


@pytest.mark.parametrize(
    "bad", ["", "median:x", "percentile", "percentile:200", "halving:0:3", "asha:1"]
)
def test_bad_rule_text(bad):
    with pytest.raises(ValueError):
        rules.parse(bad)


def test_command_line(made_up, tmp_path, capsys):
    h, j = tmp_path / "r.html", tmp_path / "r.json"
    args = ["report", str(made_up), "--mode", "min", "--rule", "halving:2:3", "--html", str(h)]
    assert main([*args, "--json", str(j)]) == 0
    out = capsys.readouterr().out
    assert "Suggested" in out and "Your rule" in out and "val_loss" in out
    d = json.loads(j.read_text())
    assert d["runs"] == 80 and d["yours"]["spec"] == "halving:2:3"
    page = h.read_text()
    assert page.count('class="hit"') == len(d["rules"]) and "http" not in page
    assert main(["check", str(made_up), str(made_up), "--mode", "min"]) == 0


def test_names_are_escaped():
    g = np.random.default_rng(1)
    s = sweep_of(np.cumsum(-g.random((20, 10)), 1))
    s.names = ["<script>x</script>"] * 20
    assert "<script>x" not in report.as_html(s, adv.advise(s))


def test_errors_are_one_line(tmp_path, capsys, made_up):
    assert main(["report", "nowhere.csv"]) == 2
    assert main(["report", str(made_up)]) == 2
    assert main(["report", str(made_up), "--mode", "min", "--metric", "x"]) == 2
    err = capsys.readouterr().err
    assert err.count("sweep-regret: ") == 3 and "Traceback" not in err


def test_optunas_default_has_a_public_record_whatever_the_first_step_is():
    g = np.random.default_rng(1)
    v = np.cumsum(-g.random((30, 20)), 1)
    s = build([Run(str(i), np.arange(1, 21) * 1000, x) for i, x in enumerate(v)])
    a = adv.advise(s)
    assert a.default.public == adv.record()["cost"]["pct-50-5-0"]
    assert len(a.rows) == len({r.rule for r in a.rows})


def test_bigger_sweeps_save_more_and_the_pick_does_not_depend_on_it(made_up):
    s = build(read_csv(made_up)[0])
    small, big = (adv.advise(s, next_runs=n) for n in (20, 200))
    assert small.default.saved < big.default.saved
    assert small.pick.rule == big.pick.rule
    assert big.pick.saved_low < big.pick.saved < big.pick.saved_high
