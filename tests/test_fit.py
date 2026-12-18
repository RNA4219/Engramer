"""Check the convex objective independently of the optimizer's root finder."""

from itertools import pairwise

import numpy as np
import pytest

from engramer._fit import fit_logits


@pytest.mark.parametrize(
    "vocab_size, l1, rows",
    [
        (2, 0.125, [[4], [1, 1], [5, 3], [999, 1]]),
        (5, 0.04, [[51, 27, 20, 1, 1], [1], [24, 6], [1, 1, 1, 1, 1]]),
        (1_000_000, 0.05, [[10**9, 1], [1] * 32, [10], [9, 9, 2]]),
    ],
)
def test_l1_optimality(vocab_size, l1, rows):
    counts = np.concatenate(rows)
    offsets = np.cumsum([0, *map(len, rows)])
    weights = fit_logits(counts, offsets, vocab_size, l1)
    assert weights.shape == counts.shape
    assert weights.dtype == np.float32
    assert np.isfinite(weights).all()

    for start, end in pairwise(offsets):
        w = weights[start:end].astype(np.float64)
        n = counts[start:end]
        # Each unobserved token has a fixed zero logit, contributing exp(0).
        exp_w = np.exp(w)
        probs = exp_w / (exp_w.sum() + (vocab_size - len(w)))
        grad = probs - n / n.sum()
        active = w != 0
        np.testing.assert_allclose(grad[active], -l1 * np.sign(w[active]), atol=1e-6)
        assert np.all(np.abs(grad[~active]) <= l1 + 1e-6)


def test_l1_prunes_exactly_and_uses_relative_frequencies():
    # [51%, 27%, 20%, 1%, 1%] yields [47%, 23%, 20%, 5%, 5%] after regularization.
    counts = np.array([51, 27, 20, 1, 1])
    offsets = np.array([0, len(counts)])
    w = fit_logits(counts, offsets, 5, 0.04)
    np.testing.assert_array_equal(np.sign(w), [1, 1, 0, -1, -1])
    np.testing.assert_allclose(w, fit_logits(100 * counts, offsets, 5, 0.04))
