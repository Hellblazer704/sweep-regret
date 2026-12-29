"""New sweeps, trained for real, with the rule running live in Optuna.

  python bench/live.py history TASK          80 runs in full, then the advice
  python bench/live.py live TASK RULE SEED TAG   60 new runs, 4 processes, RULE stopping them
  python bench/live.py all                   both, for both tasks: about two hours on 4 cores

A stopped run is told to Optuna at once and its worker moves on. Only after the sweep is over
are the stopped runs trained to the end, so that we know what stopping them really cost.
"""

import json
import multiprocessing as mp
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import optuna
import torch
from torch import nn

from sweepregret.advice import advise
from sweepregret.curves import build
from sweepregret.readers import read_csv
from sweepregret.rules import parse

ROOT = Path(__file__).resolve().parent.parent / "data" / "live"
OUT = Path(__file__).resolve().parent / "results" / "live"
FASHION = "https://huggingface.co/datasets/zalando-datasets/fashion_mnist/resolve/main/fashion_mnist/train-00000-of-00001.parquet"
TEXT = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
EPOCHS = 25
WORKERS = 4


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "fashion.pt").exists():
        import io

        import pandas as pd
        from matplotlib.image import imread

        urllib.request.urlretrieve(FASHION, ROOT / "f.parquet")
        d = pd.read_parquet(ROOT / "f.parquet").sample(12000, random_state=0)
        x = np.stack([imread(io.BytesIO(i["bytes"])) for i in d.image]).astype("f4")
        torch.save(
            (torch.tensor(x)[:, None] - 0.29, torch.tensor(d.label.values)), ROOT / "fashion.pt"
        )
    if not (ROOT / "text.pt").exists():
        text = urllib.request.urlopen(TEXT).read().decode()
        chars = sorted(set(text))
        torch.save((torch.tensor([chars.index(c) for c in text]), len(chars)), ROOT / "text.pt")


def fashion(trial, seed):
    """A small CNN on 8,000 images; yields error on 4,000 others after each epoch."""
    lr = trial.suggest_float("lr", 1e-3, 1.0, log=True)
    mom = trial.suggest_float("momentum", 0.0, 0.98)
    wd = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    drop = trial.suggest_float("dropout", 0.0, 0.7)
    width = trial.suggest_categorical("width", [8, 16, 24])
    cosine = trial.suggest_categorical("schedule", ["constant", "cosine"]) == "cosine"
    x, y = torch.load(ROOT / "fashion.pt")
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, width, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(width, 2 * width, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Dropout(drop),
        nn.Linear(2 * width * 49, 10),
    )
    opt = torch.optim.SGD(net.parameters(), lr, mom, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for epoch in range(EPOCHS):
        if cosine:
            opt.param_groups[0]["lr"] = lr * 0.5 * (1 + np.cos(np.pi * epoch / EPOCHS))
        net.train()
        for b in torch.randperm(8000, generator=g).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(net(x[b]), y[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            error = float((net(x[8000:]).argmax(1) != y[8000:]).float().mean())
        yield error  # outside no_grad: a paused generator would leave it switched on


class Chars(nn.Module):
    def __init__(self, vocab, width, drop):
        super().__init__()
        self.emb = nn.Embedding(vocab, 32)
        self.rnn = nn.GRU(32, width, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(width, vocab)

    def forward(self, x):
        return self.out(self.drop(self.rnn(self.emb(x))[0]))


def chars(trial, seed):
    """A GRU that predicts the next character of Shakespeare; yields validation loss."""
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    drop = trial.suggest_float("dropout", 0.0, 0.6)
    width = trial.suggest_categorical("width", [32, 64, 128])
    warm = trial.suggest_int("warmup_epochs", 0, 8)
    end = trial.suggest_float("end_factor", 1e-3, 1.0, log=True)
    text, vocab = torch.load(ROOT / "text.pt")
    cut = 1_000_000
    torch.manual_seed(seed)
    net = Chars(vocab, width, drop)
    opt = torch.optim.Adam(net.parameters(), lr)
    g = torch.Generator().manual_seed(seed)
    val = text[cut : cut + 200 * 65].view(200, 65)
    for epoch in range(EPOCHS):
        ramp = min(1.0, (epoch + 1) / (warm + 1))
        opt.param_groups[0]["lr"] = lr * ramp * end ** (epoch / EPOCHS)
        net.train()
        for _ in range(40):
            i = torch.randint(0, cut - 65, (32,), generator=g)
            b = text[i[:, None] + torch.arange(65)]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(b[:, :-1]).transpose(1, 2), b[:, 1:])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(val[:, :-1]).transpose(1, 2)
            loss = float(nn.functional.cross_entropy(p, val[:, 1:]))
        yield loss


TASKS = {"fashion": fashion, "chars": chars}


def worker(task, name, rule, seed, w, runs, q):
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    store = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(ROOT / f"{name}.journal"))
    )
    study = optuna.load_study(
        study_name=name,
        storage=store,
        pruner=parse(rule).pruner(),
        sampler=optuna.samplers.RandomSampler(seed=1000 * seed + w),
    )
    patience = parse(rule) if rule.startswith("patience") else None
    open_runs, rows = [], []
    while True:
        trial = study.ask()
        if trial.number >= runs:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            break
        run = TASKS[task](trial, 7919 * seed + trial.number)
        best, best_at, t0 = np.inf, -1, time.time()
        for epoch, v in enumerate(run):
            if v < best:
                best, best_at = v, epoch
            rows.append((trial.number, epoch, v, time.time() - t0, "live"))
            trial.report(v, epoch)
            if patience and epoch - best_at >= patience.a and epoch < EPOCHS - 1:
                study.tell(trial, best)  # ends early, but its best checkpoint counts
                open_runs.append((trial.number, epoch, run))
                break
            if trial.should_prune():
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                open_runs.append((trial.number, epoch, run))
                break
        else:
            study.tell(trial, best)
    done = time.time()
    for number, at, run in open_runs:
        for k, v in enumerate(run):
            rows.append((number, at + 1 + k, v, np.nan, "after"))
    q.put((done, rows))


def sweep(task, rule, seed, runs):
    import pandas as pd

    fetch()
    name = f"{task}-{seed}-{int(time.time())}"
    store = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(ROOT / f"{name}.journal"))
    )
    optuna.create_study(study_name=name, storage=store, direction="minimize")
    q = mp.get_context("spawn").Queue()
    t0 = time.time()
    ps = [
        mp.get_context("spawn").Process(target=worker, args=(task, name, rule, seed, w, runs, q))
        for w in range(WORKERS)
    ]
    for p in ps:
        p.start()
    got = [q.get() for _ in ps]
    for p in ps:
        p.join()
    d = pd.DataFrame(
        sum((r for _, r in got), []), columns=["run", "epoch", "value", "seconds", "phase"]
    )
    return d.sort_values(["run", "epoch"]), max(t for t, _ in got) - t0


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "all":
        for task in TASKS:
            if not (OUT / f"{task}-history.csv").exists():
                subprocess.run([sys.executable, __file__, "history", task], check=True)
        picks = {t: advise(build(read_csv(OUT / f"{t}-history.csv", "value")[0])) for t in TASKS}
        for seed in (2, 3, 4):
            for task, a in picks.items():
                for tag, row in (("advice", a.pick), ("optuna-default", a.default)):
                    said = dict(said_saved=row.saved, said_killed=row.killed)
                    print(json.dumps(said), flush=True)
                    cmd = [sys.executable, __file__, "live", task, row.rule.spec(), str(seed), tag]
                    subprocess.run(cmd, check=True)
        sys.exit()
    how, task = sys.argv[1:3]
    if how == "history":
        d, wall = sweep(task, "none", 1, 80)
        d.drop(columns="phase").to_csv(
            OUT / f"{task}-history.csv", index=False, float_format="%.6g"
        )
        print(task, "history", round(wall), "s")
    else:
        rule, seed = sys.argv[3], int(sys.argv[4])
        d, wall = sweep(task, rule, seed, 60)
        tag = "advice" if len(sys.argv) < 6 else sys.argv[5]
        d.to_csv(OUT / f"{task}-{tag}-{seed}.csv", index=False, float_format="%.6g")
        live = d[d.phase == "live"]
        ended = live.groupby("run").epoch.max() == EPOCHS - 1
        stopped = set(d[d.phase == "after"].run)
        full = d.groupby("run").value.min()
        seen = live.groupby("run").value.min()
        kept = seen if rule.startswith("patience") else full.drop(list(stopped))
        print(
            json.dumps(
                dict(
                    task=task,
                    rule=rule,
                    tag=tag,
                    seed=seed,
                    saved=1 - len(live) / len(d),
                    stopped=len(stopped),
                    finished=int(ended.sum()),
                    best=full.min(),
                    got=kept.min(),
                    lost_best=bool(kept.min() > full.min()),
                    regret=kept.min() - full.min(),
                    wall=wall,
                )
            ),
            flush=True,
        )
