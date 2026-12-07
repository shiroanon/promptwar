"""Meta-decision model: combines signals across detection layers.

Instead of relying solely on ``max(f.score)``, this lightweight logistic model
combines signals from rules, similarity, semantic intent, classifier,
normalization/smuggling, and provenance into a calibrated decision score.
Deterministic ``CRITICAL`` overrides and ``REDACT`` bands in ``policy.py``
remain enforced outside this model.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .dlp import is_redactable
from .types import Finding

FEATURE_NAMES: tuple[str, ...] = (
    "rule_max",
    "rule_count_norm",
    "sim_score",
    "sem_score",
    "clf_score",
    "norm_bonus",
    "untrusted",
    "non_redactable",
)

# Calibrated default weights so weak multi-layer signals combine cleanly even
# before running `make train`.
DEFAULT_WEIGHTS = np.asarray(
    [3.4, 1.2, 2.0, 2.8, 1.4, 1.1, 0.8, 1.0],
    dtype=np.float32,
)
DEFAULT_BIAS = -3.1


def extract_features(findings: list[Finding], *, untrusted: bool = False) -> np.ndarray:
    """Turn a list of layer findings into an 8-element feature vector."""
    if not findings:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    rule_scores = [f.score for f in findings if f.layer == "rules"]
    sim_scores = [f.score for f in findings if f.layer == "similarity"]
    sem_scores = [f.score for f in findings if f.layer == "semantic"]
    clf_scores = [f.score for f in findings if f.layer == "classifier"]
    norm_bonus = 1.0 if any(
        f.layer == "normalize" or (f.layer == "rules" and f.span is None) for f in findings
    ) else 0.0
    non_redactable = 1.0 if any(not is_redactable(f.category) for f in findings) else 0.0

    return np.asarray(
        [
            max(rule_scores, default=0.0),
            min(1.0, len(rule_scores) / 4.0),
            max(sim_scores, default=0.0),
            max(sem_scores, default=0.0),
            max(clf_scores, default=0.0),
            norm_bonus,
            1.0 if untrusted else 0.0,
            non_redactable,
        ],
        dtype=np.float32,
    )


class DecisionModel:
    """Lightweight meta-classifier over firewall layer signals."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = DEFAULT_BIAS,
    ):
        self.weights = (
            np.asarray(weights, dtype=np.float32) if weights is not None else DEFAULT_WEIGHTS.copy()
        )
        self.bias = float(bias)
        if self.weights.shape != (len(FEATURE_NAMES),):
            raise ValueError(f"expected {len(FEATURE_NAMES)} weights, got {self.weights.shape}")

    def score(self, findings: list[Finding], *, untrusted: bool = False) -> float:
        if not findings:
            return 0.0
        x = extract_features(findings, untrusted=untrusted)
        logit = float(x @ self.weights + self.bias)
        # Clamp for numerical stability
        logit = max(-20.0, min(20.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            w=self.weights,
            b=np.asarray([self.bias], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> DecisionModel:
        with np.load(Path(path)) as data:
            return cls(weights=data["w"], bias=float(data["b"][0]))
