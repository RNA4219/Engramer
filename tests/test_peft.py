"""Real PEFT adapters and generation, using a tiny local GPT-2."""

import pytest
import torch
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel

from engramer import EngramAdapter

peft = pytest.importorskip("peft")


@pytest.fixture
def tiny_lm():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        config = GPT2Config(
            vocab_size=16,
            n_positions=8,
            n_embd=12,
            n_head=2,
            n_layer=1,
            pad_token_id=0,
            bos_token_id=None,
            eos_token_id=None,
            tie_word_embeddings=False,
        )
        model = GPT2LMHeadModel(config).eval()
        prompts = torch.tensor([[1, 2], [3, 4]])
        memory = EngramAdapter.fit([[1, 2, 8], [3, 4, 9]], vocab_size=16, max_order=2)
        yield model, prompts, memory


@pytest.mark.parametrize("loader", ["peft", "transformers"])
@torch.no_grad()
def test_standalone_lora(tmp_path, tiny_lm, loader):
    base, prompts, memory = tiny_lm
    original = base(prompts).logits[:, -1]
    state = {k: v.clone() for k, v in base.state_dict().items()}
    memory.save_lora_pretrained(tmp_path, base, rank=2)
    assert not base.training
    torch.testing.assert_close(base.state_dict(), state)
    weights = load_file(tmp_path / "adapter_model.safetensors")
    assert {key: tuple(w.shape) for key, w in weights.items()} == {
        "base_model.model.lm_head.lora_A.weight": (2, 12),
        "base_model.model.lm_head.lora_B.weight": (16, 2),
    }

    if loader == "peft":
        model = peft.PeftModel.from_pretrained(base, str(tmp_path)).eval()
        with model.disable_adapter():
            torch.testing.assert_close(model(prompts).logits[:, -1], original)
    else:
        base.load_adapter(str(tmp_path))
        model = base.eval()

    # No custom logits processor or Engramer checkpoint at inference.
    increase = model(prompts).logits[:, -1] - original
    assert (increase[[0, 1], [8, 9]] > 1).all()
    out = model.generate(prompts, max_new_tokens=1, do_sample=False)
    assert out[:, -1].tolist() == [8, 9]


@torch.no_grad()
def test_exact_memory_on_existing_lora(tiny_lm):
    base, prompts, memory = tiny_lm
    original = base(prompts).logits[:, -1]
    config = peft.LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=["lm_head"],
        r=2,
        lora_alpha=2,
        init_lora_weights=False,
    )
    model = peft.get_peft_model(base, config).eval()
    active = model(prompts).logits[:, -1]
    assert not torch.allclose(active, original)

    processor = memory.logits_processor()
    out = model.generate(
        prompts,
        max_new_tokens=1,
        do_sample=False,
        logits_processor=[processor],
        return_dict_in_generate=True,
        output_scores=True,
    )
    torch.testing.assert_close(out.scores[0], processor(prompts, active))
    assert out.sequences[:, -1].tolist() == [8, 9]


def test_calibration_with_negatives_and_rank_limit(tmp_path, tiny_lm):
    base, _, memory = tiny_lm
    # A longer matching prompt and an unrelated prompt with a zero target.
    ids = [[7, 1, 2], [5, 6]]
    base.train()
    base.transformer.drop.eval()
    report = memory.save_lora_pretrained(
        tmp_path, base, calibration_ids=ids, strength=0.5, rank=8, batch_size=1
    )
    assert report.contexts == 2
    assert report.rank == 1
    assert report.relative_error < 0.01
    assert base.training and not base.transformer.drop.training
    assert not base.lm_head._forward_pre_hooks
    base.eval()
    original = [base(torch.tensor([p])).logits[:, -1] for p in ids]
    loaded = peft.PeftModel.from_pretrained(base, str(tmp_path)).eval()
    for p, before in zip(ids, original):
        target = memory.logits_processor(strength=0.5)(torch.tensor([p]), before)
        after = loaded(torch.tensor([p])).logits[:, -1]
        torch.testing.assert_close(after, target, atol=0.03, rtol=0)


def test_deterministic_subsampling(tmp_path, tiny_lm):
    base, _, memory = tiny_lm
    for folder in ("one", "two"):
        with pytest.warns(UserWarning, match="Sampling 1 of 2"):
            report = memory.save_lora_pretrained(tmp_path / folder, base, max_contexts=1)
        assert report.contexts == report.rank == 1
    torch.testing.assert_close(
        load_file(tmp_path / "one" / "adapter_model.safetensors"),
        load_file(tmp_path / "two" / "adapter_model.safetensors"),
    )


@pytest.mark.parametrize(
    "options",
    [
        {"rank": 0},
        {"strength": float("nan")},
        {"ridge": -1},
        {"max_contexts": 0},
        {"batch_size": 0},
        {"calibration_ids": [[1, 2, 16]]},
        {"calibration_ids": [[5, 6]]},
    ],
)
def test_reject_invalid_export(tmp_path, tiny_lm, options):
    base, _, memory = tiny_lm
    with pytest.raises(ValueError):
        memory.save_lora_pretrained(tmp_path, base, **options)
    assert not list(tmp_path.iterdir())


def test_reject_adapted_base(tmp_path, tiny_lm):
    base, _, memory = tiny_lm
    model = peft.get_peft_model(base, peft.LoraConfig(target_modules=["lm_head"]))
    with pytest.raises(ValueError, match="unadapted"):
        memory.save_lora_pretrained(tmp_path, model)


def test_reduced_rank_ridge_optimum():
    from engramer.lora import _solve

    gen = torch.Generator().manual_seed(13)
    x = torch.randn(9, 5, dtype=torch.float64, generator=gen)
    y = torch.randn(9, 7, dtype=torch.float64, generator=gen)
    x[:, 4] = x[:, 0]  # singular unregularized design
    a, b, err = _solve(x, y, rank=2, ridge=0.1)
    w = a.T.double() @ b.T.double()
    assert err == pytest.approx(float((x @ w - y).norm() / y.norm()), abs=1e-6)
    # Reference via unrestricted ridge and projection onto its top output directions.
    lam = 0.1 * x.square().sum() / len(x)
    ridge_fit = torch.linalg.solve(x.T @ x + lam * torch.eye(5, dtype=x.dtype), x.T @ y)
    q = torch.linalg.eigh(y.T @ x @ ridge_fit).eigenvectors[:, -2:]
    torch.testing.assert_close(w, ridge_fit @ q @ q.T, atol=1e-6, rtol=1e-5)
