# sweep-regret

**Would early stopping have killed the best run of your last sweep?**

![Compute saved against how often the best run was lost, on 29 public sweeps](docs/heldout.png)

Google's PD1 and LCBench hold thousands of real training runs, trained to the end. We replayed
sweeps of 80 of them with the stopping rule that Optuna uses when you don't choose one. It saved 73%
of the compute and lost the best run 26% of the time. On a WideResNet trained on SVHN it lost it 87%
of the time.

```
pip install git+https://github.com/Hellblazer704/sweep-regret
sweep-regret demo sweep.csv
sweep-regret report sweep.csv --mode min --html report.html
```

## The problem

Early stopping ends the runs that look bad so far. Some of them would have won: a low learning rate,
a long warm-up or strong regularisation starts slowly. **You never find out**, because the run was
stopped. The usual settings are defaults, or numbers from someone else's model.

## Why it matters

Too careful, and you pay for runs that never had a chance. Too eager, and the sweep hands you its
second or tenth best model without a word. If you have one sweep that ran in full, you can measure
both instead of guessing.

## What it does

- Reads logs you already have: CSV, Weights & Biases chart exports, TensorBoard, Optuna, MLflow.
- **Replays 105 rules** on them as an asynchronous sweep with your number of workers: median and
  percentile, successive halving, Hyperband, patience.
- Shows for each what it saves, how often it misses the best run, and what that costs in your metric.
- Compares with the dullest way to save compute: running fewer configurations.
- Suggests a rule and prints the Optuna code for it.
- `check` compares what a report said with what a later sweep did.

**Every decision matches Optuna's.** The tests drive a real Optuna study and the replay side by side,
120 sweeps with crossing curves, ties, NaN and failures, and every run must stop at the same step.

```
                    compute  misses the   expected  your best run
                      saved    best run       loss        missed*
Optuna's default        74%         55%    0.00074            88%
Suggested               31%          5%    2.4e-05             7%

Optuna's default: median, from step 0, after 5 finished runs
Suggested:        top 75%, from step 7000, after 15 finished runs
```

That is a report on 80 of the SVHN runs. [Screenshot of the HTML version](docs/report.png).

## How it works

```mermaid
flowchart LR
  A[Logs] --> B[Curves on<br>shared steps]
  B --> C[Random half of the runs,<br>random order, N workers]
  C --> D[Replay 105 rules<br>300 times each]
  D --> E[Saved, missed, lost<br>on your sweep]
  R[(Same figures on<br>19 public sweeps)] --> F
  E --> F[Combine and suggest]
  F --> G[Terminal, HTML, JSON,<br>Optuna code]
```

**The hard part is not the replay. It is not fooling yourself afterwards.** Try 105 rules on one
sweep, keep the one that looks best, and you have picked the luckiest. On the public sweeps such
picks cost 2.5 times what they were meant to. One sweep has one winner, so it says little about how
winners behave.

So each rule's cost on your sweep is averaged with its cost on 19 public sweeps, which count as much
as 80 of your runs. The pick must then stay under half of the allowed cost. By default, the allowed
cost is what you would lose by leaving out one run in ten at random.

Details are in [docs/design.md](docs/design.md). What went wrong on the way is in
[docs/write-up.md](docs/write-up.md).

**Built with** Python, NumPy, pandas and Numba. PyTorch and Optuna for the live test.

## Usage

```
sweep-regret report runs.csv --metric val_loss --mode min --workers 8
sweep-regret report wandb_export.csv --mode min          # the CSV from a W&B line chart
sweep-regret report runs/ --metric val/acc --mode max    # TensorBoard folders
sweep-regret report study.db --study my-study            # Optuna, direction is read from it
sweep-regret report mlflow.db --metric val_loss --mode min

sweep-regret report runs.csv --mode min --rule halving:2:3      # judge the rule you use now
sweep-regret report runs.csv --mode min --tolerance 0.002       # set the acceptable loss yourself
sweep-regret report runs.csv --mode min --next-runs 200         # the next sweep is bigger
sweep-regret check last_month.csv this_month.csv --mode min     # was the report right?
```

A CSV needs one row per report with a run, a step and a value. Add `--seconds COLUMN` to count
compute in time instead of steps. From Python:

```python
from sweepregret import Run, advise, build

sweep = build([Run("a", steps, values), ...], mode="max")
advice = advise(sweep, workers=8)
print(advice.pick.rule.optuna(), advice.pick.saved, advice.pick.killed)
```

**Use a sweep that ran in full.** Nobody knows how a stopped run would have ended, so stopped runs are
left out. Any run that ends before the longest ones, by more than one report, counts as stopped, whatever
its status says. With fewer than 16 runs left there is no report. If a fifth or more were left out, the
report starts with a warning, because the survivors make every rule look safe. `--short-runs finished`
turns this off, for runs that differ in length on purpose.

## Results

The method was chosen on 19 public sweeps and frozen. Then the 29 others were scored once. The tool
saw 80 runs, and its pick was scored on runs it had not seen: 80 at a time, 4 workers, 4 different
histories per sweep. A cost of 1 is what leaving out one run in ten at random would lose.

| Rule | Compute saved | Best run lost | Mean cost | Worst cost | Over 1 |
|---|---|---|---|---|---|
| **Suggested** | 43% | 5.6% | **0.52** | 5.7 | 15% |
| One fixed rule for everybody | 35% | 3.7% | 0.50 | 8.2 | **10%** |
| Best-looking rule on your sweep | 72% | 17% | 2.47 | 14.8 | 62% |
| Optuna's default median | 73% | 26% | 4.61 | 32.0 | 76% |
| Optuna's default successive halving | 90% | 52% | 13.95 | 74.8 | 97% |

- **The fixed rule is nearly as good.** `PercentilePruner(75.0, n_startup_trials=15)` with a warm-up of
  5% of the training is what the design sweeps favour with no look at your logs. Looking adds
  about 8 points of saving at the same mean cost. On the 23 LCBench sweeps the fixed rule was safer
  (cost 0.16 against 0.46, 35% saved against 46%). On the 6 PD1 sweeps it was worse (1.83 against
  0.77) at the same saving, and on SVHN with batch size 256 it lost the best run about half of the time
  (48%).
- **A lost best run is often a small loss.** On SVHN the default's 87% cost 0.18 points of error on
  average, on ImageNet (a design sweep) 0.30 to 0.35 points, on CIFAR-100 0.44. In 27 of the 29 sweeps the
  default still beat running fewer configurations in full with the same compute. On SVHN it did not:
  running a quarter of the configurations to the end was better. Whether that is worth 73% less
  compute is your call. The tool's job is to show the price.
- **Its own forecasts are a bit rosy.** It said its picks would lose the best run 3.9% of the time.
  It was 5.6%. The saving was off by 2.5 points on average.
- **On a single sweep the promised miss rate can be far too low.** The worst case above is an SVHN history:
  6% promised, 35% lost. A later check by this project, on 480 new runs of a small CNN on CIFAR-100, found
  the same. The picks promised 3 to 4% and lost the best run 14.5% of the time on average, up to 38%.
  The loss there was 0.10 points of error on average. On two other new sweeps, KMNIST and DBpedia, it was
  under 0.5%. Read a low miss rate as "probably fine", not as a guarantee.

### Live sweeps

A replay is still a replay. So we trained two small models for real: a CNN on Fashion-MNIST and a GRU on
Shakespeare, 25 epochs each. First 80 runs in full, to get the suggestion. Then six new sweeps of 60 runs
with it live in Optuna, and six with Optuna's default, 4 processes each. After every sweep we finished
the stopped runs, to know what they would have become.

| Task | Rule | Predicted saving, 8 of 10 | Live saving, three sweeps | Best run lost |
|---|---|---|---|---|
| CNN | Suggested | 37% (26 to 47%) | 23%, 36%, 44% | 0 of 3 |
| CNN | Optuna's default | 66% (57 to 75%) | 69%, 66%, 73% | 0 of 3 |
| GRU | Suggested | 33% (19 to 50%) | 46%, 28%, 46% | 0 of 3 |
| GRU | Optuna's default | 65% (55 to 74%) | 73%, 50%, 72% | 0 of 3 |

- The savings hold: 10 of 12 sweeps fell in the range, and averages were off by at most 7 points.
- **The default lost nothing here.** The report gave it a 1 in 5 chance per sweep, so none in six
  happens about one time in four. Twelve sweeps can check savings. They can't check rare losses.
- These sweeps changed the tool. It first predicted savings for a sweep half as big, which was too low,
  because a rule waits for its first finished runs. It now uses the size you plan, and the table above
  shows predictions made that way, after the fact.

**Speed:** 1.9 s for a report on 80 runs with 40 reports each (median of 3; 4 virtual cores of an Intel Xeon at
2.1 GHz, 16 GB, Python 3.12). The very first run also compiles, which takes about 10 s.

Reproduce with [bench/README.md](bench/README.md). The data is downloaded, not included.

## Other tools

- [Optuna](https://github.com/optuna/optuna) and [Ray Tune](https://github.com/ray-project/ray) stop
  live runs. This tells you which of their settings to use.
- [Syne Tune](https://github.com/syne-tune/syne-tune) simulates tuning methods on tabulated
  benchmarks, LCBench among them. Use it to compare tuning algorithms, including ones that choose
  the next configuration. This works on your own logs and only judges stopping.

## Known limits

- Orders are random. If your sweep used a sampler that learns, such as TPE, later runs are better than
  earlier ones, and stopping changes what is tried next. The replay does not model that.
- The next sweep must resemble the last: same length, similar search space. Shorter training or a new
  model needs a new full sweep.
- 80 runs are a good history. Below 40 the suggestion comes mostly from the public sweeps, which are
  image, text and tabular training, not reinforcement learning or very large models.
- Your own `--tolerance` turns the public record off, and with it the protection against lucky picks.
- Optuna's rules only. Ray's ASHA decides at the same points but promotes differently.
- Optuna has no patience rule, so for that one you get instructions instead of a pruner.
- The W&B reader follows the column names of their chart export. It was tested on a file written to
  match them, not on an account.

## Trade-offs

- The replay copies Optuna's odd corners, such as judging a run by its best value but against the
  others' value at the same step. A cleaner rule would be a different rule from the one you run.
- Losses come from half-size replays, which let different runs win, at the price of describing a smaller
  sweep. In bigger sweeps eager rules lose the best run more often. Savings use the size you plan.
- Numba makes 300 replays of 105 rules take seconds, but adds a large dependency.

## Later

Rules that extrapolate the curve, sweeps driven by TPE, Ray's ASHA, the W&B API.

## Tests

```
pip install -e ".[dev]"
pytest
```

They compare every decision with Optuna, check that changing what a stopped run would have done later
changes nothing, work small sweeps by hand, check the fewer-runs formula against simulation, and read
real Optuna, TensorBoard and MLflow-shaped files.

MIT licence. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
