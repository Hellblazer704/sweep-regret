"""Public training curves, as Sweeps. Nothing here is redistributed; `python bench/data.py`
downloads and converts it into data/."""

import gzip
import json
import pickle
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from sweepregret.curves import Run, Sweep, build

ROOT = Path(__file__).resolve().parent.parent / "data"
PD1 = "https://storage.googleapis.com/gresearch/pint/pd1.tar.gz"
LCBENCH = "https://ndownloader.figshare.com/files/21188598"

# Split fixed before any rule was scored. Tasks with under 12 evaluations per run are left out.
PD1_DEV = [
    "mnist-max_pooling_cnn-256",
    "mnist-simple_cnn-256",
    "fashion_mnist-max_pooling_cnn-256",
    "fashion_mnist-simple_cnn-256",
    "cifar10-wide_resnet-256",
    "imagenet-resnet-512",
    "imagenet-resnet-256",
]
PD1_HELD = [
    "cifar100-wide_resnet-256",
    "svhn_no_extra-wide_resnet-256",
    "svhn_no_extra-wide_resnet-1024",
    "translate_wmt-xformer_translate-64",
    "lm1b-transformer-2048",
    "uniref50-transformer-128",
]


def pd1(task: str) -> Sweep:
    """Every run of one PD1 task with its own random settings ("unmatched", phase 1)."""
    runs = pickle.loads((ROOT / "pd1_unmatched_phase1.pkl").read_bytes())[task]
    # A diverged run costs what it ran for and can never be the pick.
    return build(
        [
            Run(str(i), s, v, None, "finished" if status == "done" else "failed")
            for i, (_, status, s, v, *_) in enumerate(runs)
        ],
        "min",
        "valid/error_rate",
        max_points=60,
    )


def lcbench_names() -> tuple[list[str], list[str]]:
    names = sorted(pickle.loads((ROOT / "lc.pkl").read_bytes()))
    return names[::3], [n for i, n in enumerate(names) if i % 3]


def lcbench(name: str) -> Sweep:
    acc, sec, _ = pickle.loads((ROOT / "lc.pkl").read_bytes())[name]
    # Column 0 is before training and column 51 repeats epoch 50.
    steps = np.arange(1, 51)
    return build(
        [Run(str(i), steps, acc[i, 1:51], sec[i, 1:51]) for i in range(len(acc))],
        "max",
        "val_accuracy",
    )


def main() -> None:
    ROOT.mkdir(exist_ok=True)
    for url, name in ((PD1, "pd1.tar.gz"), (LCBENCH, "lcbench.zip")):
        if not (ROOT / name).exists():
            print("downloading", url, flush=True)
            part = ROOT / (name + ".part")
            urllib.request.urlretrieve(url, part)
            part.rename(ROOT / name)
    if not (ROOT / "pd1_unmatched_phase1.pkl").exists():
        out: dict[str, list] = {}
        with tarfile.open(ROOT / "pd1.tar.gz") as tar:
            member = tar.extractfile("pd1/pd1_unmatched_phase1_results.jsonl.gz")
            for line in gzip.open(member):
                r = json.loads(line)
                steps, values = r.get("global_step"), r.get("valid/error_rate")
                if steps is None or values is None:
                    steps, values = [], []
                task = f"{r['dataset']}-{r['model']}-{r['hps.batch_size']}"
                v = np.array([np.nan if x is None else x for x in values], float)
                out.setdefault(task, []).append(
                    (r["trial_dir"], r["status"], np.array(steps, float), v)
                )
        (ROOT / "pd1_unmatched_phase1.pkl").write_bytes(pickle.dumps(out))
    if not (ROOT / "lc.pkl").exists():
        with zipfile.ZipFile(ROOT / "lcbench.zip") as z:
            raw = json.loads(z.read("data_2k_lw.json"))
        out = {}
        for name, runs in raw.items():
            logs = [runs[i]["log"] for i in sorted(runs, key=int)]
            acc, sec = (
                np.array([x[k] for x in logs], float) for k in ("Train/val_accuracy", "time")
            )
            out[name] = (acc, sec, np.array([len(x["time"]) for x in logs]))
        (ROOT / "lc.pkl").write_bytes(pickle.dumps(out))
    print("ready:", ROOT)


if __name__ == "__main__":
    main()
