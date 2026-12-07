"""A tiny hashed-n-gram logistic-regression classifier.

This is deliberately not a transformer. Character 3-5 grams are hashed into a
fixed vector with CRC32 (deterministic across processes), L2-normalised, and
scored by a logistic model trained with batch gradient descent in numpy. The
resulting weights are a few tens of kilobytes, inference is sub-millisecond,
and the whole thing is reproducible from ``bench/train.py``.
"""

from __future__ import annotations

import os
import zlib
from pathlib import Path

import numpy as np

DIM = 1 << 16
NS = (3, 4, 5)
DEFAULT_RELATIVE_PATH = Path(".llmfw") / "clf.npz"


def featurize(text: str, dim: int = DIM, ns: tuple[int, ...] = NS) -> np.ndarray:
    x = np.zeros(dim, dtype=np.float32)
    normalised = " " + " ".join(text.lower().split()) + " "
    for n in ns:
        for i in range(len(normalised) - n + 1):
            gram = normalised[i : i + n]
            x[zlib.crc32(gram.encode("utf-8")) % dim] += 1.0
    words = normalised.split()
    for i in range(len(words)):
        x[zlib.crc32(f"w1:{words[i]}".encode()) % dim] += 1.5
        if i + 1 < len(words):
            x[zlib.crc32(f"w2:{words[i]} {words[i+1]}".encode()) % dim] += 2.0
    norm = float(np.linalg.norm(x))
    if norm > 0:
        x /= norm
    return x


def train(
    texts: list[str],
    labels: list[int],
    *,
    dim: int = DIM,
    ns: tuple[int, ...] = NS,
    epochs: int = 400,
    lr: float = 0.5,
    l2: float = 1e-4,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same length")
    if not texts:
        raise ValueError("cannot train on an empty corpus")

    rng = np.random.default_rng(seed)
    x = np.stack([featurize(t, dim, ns) for t in texts]).astype(np.float32)
    y = np.asarray(labels, dtype=np.float32)
    n = len(y)
    pos = max(1, int(y.sum()))
    neg = max(1, n - pos)
    sample_weight = np.where(y > 0.5, n / (2.0 * pos), n / (2.0 * neg)).astype(np.float32)

    w = rng.normal(0.0, 0.01, size=dim).astype(np.float32)
    b = 0.0
    for _ in range(epochs):
        logits = x @ w + b
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = (probs - y) * sample_weight
        grad_w = (x.T @ err) / n + l2 * w
        grad_b = float(err.mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return w, float(b)


class Classifier:
    def __init__(self, w: np.ndarray, b: float, dim: int = DIM, ns: tuple[int, ...] = NS):
        self.w = np.asarray(w, dtype=np.float32)
        self.b = float(b)
        self.dim = int(dim)
        self.ns = tuple(ns)
        if self.w.shape != (self.dim,):
            raise ValueError(f"weight shape {self.w.shape} != ({self.dim},)")

    def score(self, text: str) -> float:
        x = featurize(text, self.dim, self.ns)
        logit = float(x @ self.w + self.b)
        return float(1.0 / (1.0 + np.exp(-logit)))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            w=self.w,
            b=np.asarray([self.b], dtype=np.float32),
            dim=np.asarray([self.dim], dtype=np.int64),
            ns=np.asarray(self.ns, dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | Path) -> Classifier:
        with np.load(Path(path)) as data:
            return cls(
                w=data["w"],
                b=float(data["b"][0]),
                dim=int(data["dim"][0]),
                ns=tuple(int(v) for v in data["ns"]),
            )


def default_classifier_path() -> Path | None:
    env = os.environ.get("LLMFW_CLF")
    if env:
        candidate = Path(env)
        return candidate if candidate.exists() else None
    for candidate in (DEFAULT_RELATIVE_PATH, Path.home() / ".cache" / "llmfw" / "clf.npz"):
        if candidate.exists():
            return candidate
    return None
