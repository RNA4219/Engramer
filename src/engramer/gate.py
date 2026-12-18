"""Small supervised, L2-regularized logistic confidence gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


class ConfidenceGate:
    """Learn P(correct route | retrieval features) from labeled queries.

    Labels are canonical prompt indices or None for out-of-scope queries.
    Train on separate queries from those used to fit prototypes or evaluate.
    A missing bucket, negative winner, or tied winner is always rejected.
    """

    def __init__(self, weights, *, threshold=0.5):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.threshold = float(threshold)
        if (
            self.weights.shape != (5,)
            or not np.isfinite(self.weights).all()
            or not 0 < self.threshold < 1
        ):
            raise ValueError("invalid gate weights or threshold")

    @classmethod
    def fit(cls, index, texts, owners, *, ridge=0.01, threshold=0.5):
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        candidates = index.candidates(texts)
        owners = list(owners)
        if len(candidates) != len(owners) or any(
            o is not None and (type(o) is not int or not 0 <= o < len(index.token_ids))
            for o in owners
        ):
            raise ValueError("expected one canonical index or None per query")
        usable = [
            (f, int(o is not None and o == winner))
            for (winner, f), o in zip(candidates, owners)
            if winner is not None
        ]
        if not usable or len({y for _, y in usable}) < 2:
            raise ValueError("gate needs both correct and incorrect eligible routes")
        x = np.array([f for f, _ in usable], dtype=np.float64)
        y = np.array([y for _, y in usable], dtype=np.float64)
        w = np.zeros(x.shape[1])

        # Damped Newton, convex objective including a small intercept penalty.
        def objective(v):
            z = x @ v
            return np.mean(np.logaddexp(0, z) - y * z) + ridge * (v @ v) / 2

        for _ in range(100):
            p = _sigmoid(x @ w)
            grad = x.T @ (p - y) / len(y) + ridge * w
            if np.linalg.norm(grad) < 1e-9:
                break
            h = (x.T * (p * (1 - p))) @ x / len(y) + ridge * np.eye(len(w))
            step = np.linalg.solve(h, grad)
            scale = 1.0
            old = objective(w)
            while scale > 1e-8 and objective(w - scale * step) > old:
                scale *= 0.5
            w -= scale * step
        return cls(w, threshold=threshold)

    def probability(self, features):
        return float(_sigmoid(np.asarray(features) @ self.weights))

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "confidence_gate.json").write_text(
            json.dumps(
                {
                    "format": "engramer-gate-1",
                    "weights": self.weights.tolist(),
                    "threshold": self.threshold,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def from_pretrained(cls, directory):
        data = json.loads(
            (Path(directory) / "confidence_gate.json").read_text(encoding="utf-8")
        )
        if data["format"] != "engramer-gate-1":
            raise ValueError("unknown gate format")
        return cls(data["weights"], threshold=data["threshold"])
