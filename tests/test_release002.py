"""Numerical optimality, adversarial abstention, disk parity and protection."""

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from engramer import ConfidenceGate, EngramAdapter, PromptIndex, SSDMemory
from engramer.lora import _solve
from engramer.residual import solve_residual


@pytest.mark.parametrize("full", [False, True])
def test_residual_kkt(full):
    rng = np.random.default_rng(23)
    for _ in range(30):
        z = rng.normal(0, 5, 13)
        t = np.arange(13 if full else 6)
        c = rng.integers(1, 50, len(t))
        w = solve_residual(z, t, c, 0.05)
        zz = z.copy()
        zz[t] += w
        p = np.exp(zz - np.logaddexp.reduce(zz))
        grad = p[t] - c / c.sum()
        active = np.abs(w) > 1e-6
        np.testing.assert_allclose(grad[active], -0.05 * np.sign(w[active]), atol=1e-6)
        assert np.all(np.abs(grad[~active]) <= 0.050001)


def test_residual_already_known_and_extreme():
    assert solve_residual([0, 10, 0], [1], [1], 0.05)[0] == 0
    w = solve_residual([0, -1000, 0], [1], [1], 0.05)
    assert np.isfinite(w).all() and w[0] > 1000


def test_residual_model_ssd_roundtrip(tmp_path):
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=16, n_positions=8, n_embd=12, n_head=2, n_layer=1)
    )
    memory = EngramAdapter.fit([[1, 2, 8], [3, 4, 9]], vocab_size=16, model=model)
    assert model.training
    assert all(p.grad is None for p in model.parameters())
    memory.save_pretrained(tmp_path)
    memory.save_ssd_pretrained(tmp_path)
    with SSDMemory.from_pretrained(tmp_path, cache_mib=1) as disk:
        assert disk.nnz == memory.nnz and disk.num_contexts == memory.num_contexts
        prompts = torch.tensor([[1, 2], [3, 4], [5, 6], [4, 2]])
        scores = torch.randn(4, 16)
        torch.testing.assert_close(
            disk.logits_processor()(prompts, scores), memory.logits_processor()(prompts, scores)
        )
        assert disk.lookup([2**32 + 1, 2]) == {}
        assert disk.lookup([1, 2]) == EngramAdapter.from_pretrained(tmp_path).lookup([1, 2])
        with pytest.raises(Exception, match="readonly"):
            disk._db.execute("DELETE FROM memory")


def test_protection_reduces_anchor_delta():
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(10, 8, generator=gen, dtype=torch.float64)
    x0 = torch.randn(15, 8, generator=gen, dtype=torch.float64)
    y = torch.randn(10, 4, generator=gen, dtype=torch.float64)
    a, b, _ = _solve(x, y, 2, 0.001)
    c, d, error = _solve(x, y, 2, 0.001, x0, 20.0)
    assert torch.linalg.norm(x0 @ c.double().T @ d.double().T) < torch.linalg.norm(
        x0 @ a.double().T @ b.double().T
    )
    assert np.isfinite(error)


def test_gate_training_and_abstention(tmp_path):
    idx = PromptIndex(
        [[1, 2], [3, 4]],
        [("007",), ("008",), ("008",)],
        np.array([0, 1, -1]),
        np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32),
        "test",
        lambda texts: np.array([[1.0, 0.0] if "badge" in t else [0.1, 1.0] for t in texts]),
    )
    gate = ConfidenceGate.fit(
        idx, ["badge 007", "badge 008", "rent 007"], [0, 1, None], ridge=0.001
    )
    gate.save_pretrained(tmp_path)
    loaded = ConfidenceGate.from_pretrained(tmp_path)
    assert idx.match_many(
        ["badge 007", "rent 007", "badge 009", "rent 008", "badge 7", "badge 007 008"],
        gate=loaded,
    ) == [0, None, None, None, None, None]
    with pytest.raises(ValueError):
        ConfidenceGate.fit(idx, ["badge 007"], [0])


def test_online_exact_incremental_and_reopen(tmp_path):
    from engramer import OnlineMemory

    chunks = [[[1, 2, 3], [1, 2, 4]], [[1, 2, 4], [5, 6, 7]], [[1, 2, 3], [5, 6, 7]]]
    with OnlineMemory.create(tmp_path, vocab_size=16, min_count=2) as memory:
        for chunk in chunks:
            memory.update(chunk)
        batch = EngramAdapter.fit(
            [doc for chunk in chunks for doc in chunk], vocab_size=16, min_count=2
        )
        for p in [[1, 2], [5, 6], [1, 3], [0, 0]]:
            assert memory.lookup(p) == batch.lookup(p)
        before = memory.lookup([1, 2])
        with pytest.raises(ValueError):
            memory.update([[1, 2, 3], [0, 99, 4]])
        assert memory.lookup([1, 2]) == before
    with SSDMemory.from_pretrained(tmp_path) as disk:
        assert disk.lookup([1, 2]) == before
    with OnlineMemory.from_pretrained(tmp_path) as writer:
        writer.update([[1, 2, 4]] * 8)
        assert writer.lookup([1, 2]) != before
    with pytest.raises(FileExistsError):
        OnlineMemory.create(tmp_path, vocab_size=16)


def test_intermediate_hook_cleanup_no_cache():
    from engramer import intermediate_memory

    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=16, n_positions=8, n_embd=12, n_head=2, n_layer=2)
    ).eval()
    memory = EngramAdapter.fit([[1, 2, 8]], vocab_size=16)
    ids = torch.tensor([[1, 2], [5, 6]])
    with torch.no_grad():
        before = model(input_ids=ids, use_cache=False).logits
        with intermediate_memory(model, memory, model.transformer.h[0]):
            after = model(input_ids=ids, use_cache=False).logits
            assert not torch.allclose(before[0], after[0])
            torch.testing.assert_close(before[1], after[1])
            with pytest.raises(ValueError, match="use_cache"):
                model(input_ids=ids, use_cache=True)
            model.generate(
                ids, max_new_tokens=1, use_cache=False, pad_token_id=0, eos_token_id=None
            )
        torch.testing.assert_close(before, model(input_ids=ids, use_cache=False).logits)
