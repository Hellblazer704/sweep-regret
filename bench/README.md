# Reproducing the numbers

```
pip install -e ".[bench]"
python bench/data.py          # 580 MB of downloads into data/, about 1.5 GB of memory to convert
python bench/record.py        # the public record, from the 19 design sweeps
python bench/design.py 80     # the method on the design sweeps, each dataset left out in turn
for i in 0 1 2 3; do python bench/heldout.py $i 4; done; python bench/heldout.py
python bench/charts.py
python bench/live.py all      # two hours on 4 cores
```

`results/heldout.csv` has one row per kept-aside sweep, history and method. `cost` is the loss in
units of "leaving out one run in ten at random". `results/live/` holds every curve of the live sweeps:
phase `after` marks epochs trained only after the sweep, to see what a stopped run would have done.

**Split.** PD1 by dataset: MNIST, Fashion-MNIST, CIFAR-10 and ImageNet for design; CIFAR-100, SVHN,
WMT, LM1B and UniRef50 kept aside. LCBench by name: every third dataset for design. PD1 tasks with
fewer than 12 evaluations per run are left out. The split was fixed before any rule was scored. The
kept-aside half was scored once, with the method and record as they were in commit `c830915`. Two
reporting fixes came later, and the table was computed again: a tie with the best run no longer counts
as losing it, and Optuna's default is matched with its public record when the first step is not 0.
Later the predicted saving (`said_saved`) moved from
half-size to full-size sweeps, after the live test. Every pick, saving, cost and loss stayed the same.

**Data.** [PD1](https://github.com/google-research/hyperbo#pd1-benchmark), Wang et al., CC BY 4.0.
[LCBench](https://github.com/automl/LCBench), Zimmer, Lindauer and Hutter; its figshare page states no
licence, so it is downloaded and never included here.
