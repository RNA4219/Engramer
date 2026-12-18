"""Analytical checks and adversarial inputs for semantic alignment."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from engramer.projection import SemanticProjection, mine_hard_negatives


@pytest.mark.parametrize("n,d", [(2, 11), (10, 10), (20, 4)])
def test_projection_matches_augmented_least_squares(n, d):
    rng = np.random.default_rng(45)
    x, y = rng.normal(size=(2, n, d))
    x[-1] = x[0]  # Singular input, inconsistent labels.
    anchor = np.sqrt(0.3) * np.eye(d)
    expected = np.linalg.lstsq(np.vstack([x, anchor]), np.vstack([y, anchor]), rcond=None)[0]
    model = SemanticProjection.fit(x, y, ridge=0.3)
    assert model.matrix.dtype == np.float32
    np.testing.assert_allclose(model.matrix, expected, atol=1e-6)
    z = x @ expected
    np.testing.assert_allclose(model(x), z / np.linalg.norm(z, axis=1)[:, None], atol=1e-6)


def test_projection_protects_unseen_directions_even_for_small_ridge():
    model = SemanticProjection.fit([[1, 0]] * 3, [[0, 1]] * 3, ridge=1e-16)
    out = model([[1, 0], [0, 1], [0, 0]])
    np.testing.assert_allclose(out, [[0, 1], [0, 1], [0, 0]], atol=1e-6)
    assert out.dtype == np.float32
    assert model(np.empty((0, 2))).shape == (0, 2)


def test_projection_roundtrip_and_validation(tmp_path):
    path = tmp_path / "index"
    proj = SemanticProjection.fit([[0, 1]], [[1, 0]])
    proj.save_pretrained(path)
    loaded = SemanticProjection.from_pretrained(path)
    np.testing.assert_array_equal(loaded.matrix, proj.matrix)
    with pytest.raises(ValueError, match="width"):
        loaded([[1, 2, 3]])
    save_file({"matrix": np.eye(2)}, path / "semantic_projection.safetensors")
    with pytest.raises(ValueError, match="unrecognized"):
        SemanticProjection.from_pretrained(path)


@pytest.mark.parametrize("ridge", [0, -1, np.inf, np.nan, True, "a", [1]])
def test_invalid_ridge(ridge):
    with pytest.raises(ValueError, match="ridge"):
        SemanticProjection.fit([[1]], [[1]], ridge=ridge)


@pytest.mark.parametrize("bad", [[], [[1, 2]], [[]], [[np.inf]], [[1j]], [[np.nan]]])
def test_invalid_matrices(bad):
    with pytest.raises(ValueError):
        SemanticProjection(bad)
    with pytest.raises(ValueError):
        SemanticProjection.fit(bad, [[1]])
    with pytest.raises(ValueError):
        mine_hard_negatives([[1]], bad)


def test_mining_by_cosine_stable_ties_and_input_preservation():
    p = np.array([[1, 0], [0, 0.5]])
    n = np.array([[1, 1], [0, -1], [1e-250, 0], [0, 1e250], [2, 0]])
    original = n.copy()
    top = mine_hard_negatives(p, n, k=3)
    assert top.dtype == np.int64
    assert top.tolist() == [2, 3, 4]
    assert mine_hard_negatives(p, n).tolist() == [2, 3, 4, 0, 1]
    assert mine_hard_negatives(p, n, k=0).shape == (0,)
    assert mine_hard_negatives(p, n[:0]).shape == (0,)
    np.testing.assert_array_equal(n, original)


def test_mining_both_chunk_boundaries():
    rng = np.random.default_rng(77)
    p = rng.normal(size=(513, 6))
    n = rng.normal(size=(1025, 6))
    n[-1] = p[-1]
    unit_p = p / np.linalg.norm(p, axis=1, keepdims=True)
    unit_n = n / np.linalg.norm(n, axis=1, keepdims=True)
    reference = np.argsort(-(unit_n @ unit_p.T).max(axis=1), kind="stable")[:8]
    np.testing.assert_array_equal(mine_hard_negatives(p, n), reference)


def test_mining_rejects_undefined_cosines_and_bad_counts():
    for p, n in [([[0]], [[1]]), ([[1]], [[0]]), (np.zeros((0, 1)), [[1]])]:
        with pytest.raises(ValueError):
            mine_hard_negatives(p, n)
    for k in (-1, 2.5, True, None):
        with pytest.raises(ValueError, match="nonnegative"):
            mine_hard_negatives([[1]], [[1]], k=k)
