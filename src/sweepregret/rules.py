"""Stopping rules: what they are called, their kernel parameters, and the code to use them."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import kernel


@dataclass(frozen=True)
class Rule:
    kind: int
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    hyperband_max: int = 0  # over 0 means Hyperband brackets up to this many steps

    @property
    def params(self) -> tuple[float, float, float]:
        return (self.a, self.b, self.c)

    @property
    def family(self) -> str:
        if self.kind == kernel.HALVING:
            return "hyperband" if self.hyperband_max else "halving"
        return {kernel.FULL: "none", kernel.PERCENTILE: "percentile", kernel.PATIENCE: "patience"}[
            self.kind
        ]

    def bracket_shares(self) -> np.ndarray:
        """Share of runs that Optuna's Hyperband sends to each bracket."""
        if not self.hyperband_max:
            return np.ones(1)
        k = math.floor(math.log(self.hyperband_max / self.a, self.b)) + 1
        budget = [math.ceil(k * self.b ** (k - 1 - i) / (k - i)) for i in range(k)]
        return np.array(budget, float) / sum(budget)

    def __str__(self) -> str:
        if self.kind == kernel.FULL:
            return "run everything in full"
        if self.kind == kernel.PERCENTILE:
            what = "median" if self.a == 50 else f"top {self.a:g}%"
            return f"{what}, from step {self.c:g}, after {self.b:g} finished runs"
        if self.kind == kernel.PATIENCE:
            return f"patience {self.a:g} reports, from step {self.c:g}"
        if self.hyperband_max:
            return f"Hyperband, keep 1 in {self.b:g}, first check at step {self.a:g}"
        return f"halving, keep 1 in {self.b:g}, first check at step {self.a:g}"

    def spec(self) -> str:
        """The text that `parse` turns back into this rule."""
        if self.kind == kernel.FULL:
            return "none"
        if self.kind == kernel.PERCENTILE:
            return f"percentile:{self.a:g}:{int(self.b)}:{int(self.c)}"
        if self.kind == kernel.PATIENCE:
            return f"patience:{int(self.a)}:{self.b:g}:{int(self.c)}"
        if self.hyperband_max:
            return f"hyperband:{int(self.a)}:{self.hyperband_max}:{int(self.b)}"
        return f"halving:{int(self.a)}:{int(self.b)}"

    def pruner(self) -> object:
        """The Optuna pruner itself. For patience, which Optuna lacks, one that never prunes."""
        import optuna

        x = [int(v) for v in self.params]
        if self.kind == kernel.PERCENTILE:
            return optuna.pruners.PercentilePruner(
                self.a, n_startup_trials=x[1], n_warmup_steps=x[2]
            )
        if self.kind == kernel.HALVING and self.hyperband_max:
            return optuna.pruners.HyperbandPruner(x[0], self.hyperband_max, x[1], x[2])
        if self.kind == kernel.HALVING:
            return optuna.pruners.SuccessiveHalvingPruner(x[0], x[1], bootstrap_count=x[2])
        return optuna.pruners.NopPruner()

    def optuna(self) -> str:
        """Code that builds this rule in Optuna."""
        if self.kind == kernel.FULL:
            return "optuna.pruners.NopPruner()"
        if self.kind == kernel.PERCENTILE:
            return (
                f"optuna.pruners.PercentilePruner({self.a:.1f}, n_startup_trials={int(self.b)}, "
                f"n_warmup_steps={int(self.c)})"
            )
        if self.kind == kernel.HALVING:
            extra = f", bootstrap_count={int(self.c)}" if self.c else ""
            if self.hyperband_max:
                return (
                    f"optuna.pruners.HyperbandPruner(min_resource={int(self.a)}, "
                    f"max_resource={self.hyperband_max}, reduction_factor={int(self.b)}{extra})"
                )
            return (
                f"optuna.pruners.SuccessiveHalvingPruner(min_resource={int(self.a)}, "
                f"reduction_factor={int(self.b)}{extra})"
            )
        return (
            f"# stop a run after {int(self.a)} reports without a gain over {self.b:g}, "
            f"not before step {int(self.c)};\n# keep its best checkpoint and return that value\n"
            "optuna.pruners.NopPruner()"
        )


def percentile(q: float = 50, startup: int = 5, warmup: int = 0) -> Rule:
    if not 0 <= q <= 100:
        raise ValueError("percentile must be between 0 and 100")
    return Rule(kernel.PERCENTILE, q, startup, warmup)


def halving(first: int = 1, factor: int = 4, bootstrap: int = 0) -> Rule:
    if first < 1 or factor < 2:
        raise ValueError("halving needs a first check at step 1 or later and a factor of 2 or more")
    return Rule(kernel.HALVING, first, factor, bootstrap)


def hyperband(first: int, max_step: int, factor: int = 3) -> Rule:
    if first < 1 or factor < 2 or max_step < first:
        raise ValueError("Hyperband needs 1 <= first check <= last step and a factor of 2 or more")
    return Rule(kernel.HALVING, first, factor, 0, max_step)


def patience(reports: int, min_gain: float = 0.0, warmup: int = 0) -> Rule:
    if reports < 1:
        raise ValueError("patience must be at least 1 report")
    return Rule(kernel.PATIENCE, reports, min_gain, warmup)


FULL = Rule(kernel.FULL)
OPTUNA_DEFAULT = percentile(50, 5, 0)


def grid(steps: np.ndarray) -> dict[str, Rule]:
    """The rules a report tries, under names that mean the same thing in every sweep.

    "pct-75-15-0.05" keeps the best 75%, after 15 finished runs, from 5% of training. Check
    points sit on steps that the sweep really logs, so on a coarse grid two names can be the
    same rule.
    """

    def at(share: float) -> int:
        target = steps[0] + share * (steps[-1] - steps[0])
        return int(steps[min(np.searchsorted(steps, target), len(steps) - 1)])

    out: dict[str, Rule] = {"full": FULL}
    for share in (0.0, 0.05, 0.1, 0.2, 0.33, 0.5, 0.7):
        for q in (10, 25, 50, 75, 90):
            for startup in (5, 15):
                # "From the first report" is Optuna's 0, whatever step that report has.
                warmup = at(share) if share else 0
                out[f"pct-{q}-{startup}-{share:g}"] = percentile(q, startup, warmup)
    for share in (0.0, 0.05, 0.1, 0.2, 0.33):
        for factor in (2, 3, 4):
            first = max(at(share), 1)
            out[f"halving-{factor}-{share:g}"] = halving(first, factor)
            out[f"hyperband-{factor}-{share:g}"] = hyperband(first, int(steps[-1]) + 1, factor)
    for share in (0.05, 0.1, 0.2, 0.3):
        out[f"patience-{share:g}"] = patience(max(1, round(share * len(steps))))
    return out


def parse(text: str) -> Rule:
    """median | percentile:Q:STARTUP:WARMUP | halving:FIRST:FACTOR | hyperband:FIRST:MAX:FACTOR
    | patience:REPORTS"""
    name, *rest = text.lower().split(":")
    makers = {"median": 2, "percentile": 3, "halving": 2, "hyperband": 3, "patience": 3}
    if name == "none" and not rest:
        return FULL
    try:
        x = [float(r) for r in rest]
        if name not in makers or len(x) > makers[name]:
            raise ValueError
        if name == "median":
            return percentile(50, *(int(v) for v in x))
        if name == "percentile":
            return percentile(x[0], *(int(v) for v in x[1:]))
        if name == "halving":
            return halving(*(int(v) for v in x))
        if name == "hyperband":
            return hyperband(*(int(v) for v in x))
        gain, warmup = [*x[1:], 0.0, 0.0][:2]
        return patience(int(x[0]), gain, int(warmup))
    except (ValueError, TypeError, IndexError) as err:
        detail = f" ({err})" if str(err) else ""
        raise ValueError(
            f"cannot read rule {text!r}{detail}. Use median[:STARTUP[:WARMUP]], "
            "percentile:Q[:STARTUP[:WARMUP]], halving:FIRST:FACTOR, "
            "hyperband:FIRST:MAX_STEP[:FACTOR] or patience:REPORTS[:MIN_GAIN[:WARMUP]]"
        ) from None
