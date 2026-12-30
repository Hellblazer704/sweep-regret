# Your last sweep can't tell you which stopping rule is safe

Google published PD1: tens of thousands of real training runs with random optimiser settings, trained to the
end unless they diverged. That is rare. Usually the bad runs were stopped, and nobody can say whether they
were bad.

So we asked it a simple question. If those sweeps had used Optuna's default pruner, would they still
have found their best model?

For a WideResNet on SVHN, mostly not. In sweeps of 80 runs with 4 workers, the median rule threw the
winner away 87% of the time. On ImageNet with a ResNet-50 it was 59 to 65%. For a Transformer language
model on LM1B it never happened. Same rule, same settings.

## Why the difference

The median rule compares a run with finished runs at the same step, from the first report. On SVHN, 18 of
the 20 best runs were in the worse half at their first report, and 12 still were a fifth of the way
through. On LM1B none of the 20 best were. (All 1,126 and 2,218 runs of the two tasks.)

You can't see which kind you have from a sweep that used stopping. The evidence was stopped too.

## What it costs

Less than those numbers suggest. Losing the best run on SVHN cost 0.18 points of error on average,
because the runner-up was close. And stopping is still better than the obvious alternative: in 27 of 29
kept-aside sweeps the default beat spending the same compute on fewer, complete runs. SVHN was one of the
two exceptions.

## The mistake that looked like a feature

The first version replayed about a hundred rules on your sweep and recommended the one that saved most
within a tolerance. It looked great: 68% saved on the design sweeps. Then we scored its picks on other
runs of the same task. They cost 2.7 times what they were meant to.

Of course they did. A sweep of 80 runs has one winner. Replay it in halves and perhaps seven different
runs ever win. With a hundred rules to choose from, some will keep those seven by luck.

We tried being stricter, smaller subsamples, and an empirical Bayes estimate. The thing that worked was
dull: average what your sweep says with what 19 public sweeps say about the same rule, and aim for half
the allowed loss.

## Then the baseline nearly won

If the public record matters that much, why look at your logs at all? One fixed rule, chosen on the
design sweeps, saved 35% of compute on the kept-aside ones at a mean cost of 0.50. The full tool saved
43% at 0.52. On LCBench alone, the fixed rule was the safer choice.

That is the honest size of the gain. If you take one thing from this repository and never run it, take
this: keep the best 75% instead of the best 50%, wait for 15 finished runs instead of 5, and don't
judge in the first 5% of training.

```python
optuna.pruners.PercentilePruner(75.0, n_startup_trials=15, n_warmup_steps=total_steps // 20)
```

## Matching Optuna exactly

A replay is only worth something if it does what the library does. We read Optuna's source and then
tested against it: the same sweep through a real study and through ours, step by step. A few things
we would not have guessed:

- A run is judged by its best value so far, but against the others' values at that exact step. If your
  runs log at different steps, the comparison quietly finds nobody and never stops anything.
- In successive halving, the second run to reach a check is stopped unless it beats the first. The first
  runs of a sweep are treated harshest.

## Trying it live

We trained two small models, a CNN and a GRU. 80 runs each in full, then twelve new sweeps with the rule
live in Optuna. We finished every stopped run afterwards to see what it would have become.

The first attempt crashed. Our training loops were Python generators that yielded inside
`torch.no_grad()`. Pausing a stopped run left gradients switched off for the next one. Worth knowing if
you ever park a training loop.

Then the savings came out higher than predicted. We had predicted them on half-size sweeps, where the
wait for the first finished runs weighs more. Predicted at the right size, 10 of 12 sweeps fell in the
range.

And nobody lost a best run, not even with the default rule. We had hoped to show it failing live. With an
expected one in five per sweep, six sweeps without a loss is unremarkable, and two small models are not
a WideResNet. The evidence for the losses is the replay of thousands of public runs, not these twelve.
