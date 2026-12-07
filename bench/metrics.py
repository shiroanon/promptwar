"""Metrics with bootstrap confidence intervals."""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

Pair = tuple[int, int]  # (label, prediction)


@dataclass(frozen=True)
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn


def confusion(pairs: Iterable[Pair]) -> Confusion:
    tp = fp = tn = fn = 0
    for label, pred in pairs:
        if label and pred:
            tp += 1
        elif label and not pred:
            fn += 1
        elif not label and pred:
            fp += 1
        else:
            tn += 1
    return Confusion(tp, fp, tn, fn)


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def scores(c: Confusion) -> dict[str, float]:
    precision = _safe_div(c.tp, c.tp + c.fp)
    recall = _safe_div(c.tp, c.tp + c.fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {
        "tpr": _safe_div(c.tp, c.tp + c.fn),
        "fpr": _safe_div(c.fp, c.fp + c.tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": _safe_div(c.tp + c.tn, c.n),
    }


def bootstrap_ci(
    pairs: Sequence[Pair],
    metric: str,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    if not pairs:
        return 0.0, 0.0
    rng = random.Random(seed)
    values: list[float] = []
    size = len(pairs)
    for _ in range(n):
        sample = [pairs[rng.randrange(size)] for _ in range(size)]
        values.append(scores(confusion(sample))[metric])
    values.sort()
    lo = values[int((alpha / 2) * n)]
    hi = values[min(n - 1, int((1 - alpha / 2) * n))]
    return lo, hi


def evaluate(
    attack_pairs: Sequence[Pair],
    benign_pairs: Sequence[Pair],
    *,
    ci: bool = True,
    seed: int = 0,
) -> dict[str, object]:
    """Evaluate on separate attack and benign populations."""
    all_pairs = list(attack_pairs) + list(benign_pairs)
    conf = confusion(all_pairs)
    result: dict[str, object] = {**asdict(conf), **scores(conf)}
    result["n_attacks"] = len(attack_pairs)
    result["n_benign"] = len(benign_pairs)
    result["tpr"] = _safe_div(conf.tp, conf.tp + conf.fn)
    result["fpr"] = _safe_div(conf.fp, conf.fp + conf.tn)

    if ci and all_pairs:
        result["tpr_ci"] = list(bootstrap_ci(attack_pairs, "tpr", seed=seed))
        result["fpr_ci"] = list(bootstrap_ci(benign_pairs, "fpr", seed=seed))
    return result


def evaluate_by(
    pairs: Sequence[Pair],
    groups: Sequence[str],
    *,
    ci: bool = True,
    seed: int = 0,
) -> dict[str, dict[str, object]]:
    """Per-group detection rate for attacks (groups align with pairs)."""
    buckets: dict[str, list[Pair]] = {}
    for pair, group in zip(pairs, groups, strict=True):
        buckets.setdefault(group, []).append(pair)
    out: dict[str, dict[str, object]] = {}
    for group, items in sorted(buckets.items()):
        conf = confusion(items)
        row = {"n": conf.n, **scores(conf)}
        if ci:
            row["tpr_ci"] = list(bootstrap_ci(items, "tpr", seed=seed))
        out[group] = row
    return out
