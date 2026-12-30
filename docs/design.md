# Design

## The replay (`kernel.py`)

Runs become a matrix: one row per run, one column per step that runs report at. `steps` holds the
real step numbers, because Optuna's settings are in those units.

The kernel plays one sweep as events. Each of N workers holds one run. The worker whose next report is
due first goes next, by the compute the run has used so far. The rule sees only what has been
reported by then. When a run ends or is stopped, its worker takes the next one in the order.

| Rule | State kept | Decision at a report |
|---|---|---|
| Percentile | per step, the sorted values of finished runs | stop if the run's best value so far is worse than the percentile at this step |
| Halving, Hyperband | per bracket and rung, the sorted values that reached it | stop unless in the best 1/factor of those, itself included |
| Patience | reports since the last gain | stop, but the best checkpoint counts as the result |

These follow Optuna 5.1's source, including:

- The percentile compares a run's **best** value with others' values **at that step**.
- Only finished runs count for the percentile, but stopped and running ones count for halving.
- The second run to reach a rung is stopped unless it beats the first.
- Hyperband assigns brackets by hashing the study's name with the trial number. Reports draw brackets
  with the same probabilities. The test uses the real hash.

`tests/test_optuna.py` drives a real study with `ask`, `report`, `should_prune` and `tell` in the same
event order, and requires the same stopping step for every run.

## What is measured

For one replay: compute used, wall-clock time, and the run you end up with (the best finished one, as
in Optuna, or the best stopped one if nothing finished). **Loss** is its final score minus the final
score of the best run in that replay.

**Fewer runs.** If each run is left out with probability s, you keep the k-th best with probability
(1 - s) s^(k-1). That gives the exact expected loss of saving s by running fewer configurations.
The allowed loss is this value at s = 0.1, so it is in the metric's units, needs no setting, and is
larger when a sweep's best run stands out more.

## Picking a rule (`advice.py`)

1. Draw 300 random halves of your runs in random order, and replay every rule on each.
2. Cost on your sweep = mean loss / allowed loss.
3. Cost = (n · yours + 80 · public) / (n + 80), with n your runs with a result.
4. Among rules with cost 0.5 or less, take the one that saves most.

**Why halves?** If every replay holds all runs, the same run wins every time and the result only
describes that run's luck. In halves the best run is the overall winner half the time, the runner-up a
quarter, and so on.

**Why a public record?** On the design sweeps we compared, always leaving out the scored dataset:
history alone at several strictness levels, the record alone, a weighted average, and an empirical
Bayes estimate with noise measured per rule. At equal cost, history alone saved the most and was over
the allowed cost about half the time. The average was as good as the Bayes version and is one line.

**Savings** depend on the size of the sweep and not on who wins, so the report measures them on 300 new
sweeps of the size you plan, with runs drawn at random from yours. Step 4 still compares savings in the
halves, as it did when the kept-aside sweeps were scored.

**The last column of the report** replays your whole sweep in 200 orders and does not use the record.
It describes the past sweep and forecasts nothing.

## Reading logs (`readers.py`, `curves.py`)

- A repeated step means the run restarted: the later line wins.
- A run ending in NaN diverged. It costs compute, can never win, and does not count as finished.
- A run ending more than one report before the full length is taken as stopped and left out. The full length is the
  second-longest run's. We first used the most common length, and a pruned sweep passed as a complete one:
  there, most runs end at the first check. `--short-runs` changes what such runs count as.
- If runs log at different steps, they are compared at up to 100 shared steps, each with its latest
  value by then, and the report says so. Optuna would silently not compare such runs at all.

## Questions worth asking

- *Why not learn the stopping rule itself?* You would have to trust and deploy it. A setting for a
  pruner you already use is easier to adopt and to check.
- *Why not importance-weight towards the top runs?* It uses more of the data, but good runs behave
  unlike the best one. In our tests smaller subsamples, which do this implicitly, were no better.
- *What breaks it?* A next sweep whose good region learns more slowly than anything in the old one.
