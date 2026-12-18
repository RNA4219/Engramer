"""Offline integration with the real Transformers generation loop."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from engramer import EngramAdapter


def make_tokenizer(cities="Paris Tokyo"):
    words = f"[PAD] [UNK] Ada Ken lives in {cities}".split()
    vocab = {word: i for i, word in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


@pytest.mark.parametrize("num_beams", [1, 2])
def test_generate_after_reload(tmp_path, num_beams):
    tokenizer = make_tokenizer()
    texts = ["Ada lives in Paris", "Ken lives in Tokyo"]
    adapter = EngramAdapter.fit_texts(texts, tokenizer, min_order=2, max_order=3)
    adapter.save_pretrained(tmp_path)
    reloaded = EngramAdapter.from_pretrained(tmp_path, tokenizer=tokenizer)

    # Flat base logits isolate the adapter. At step two both prompts end with
    # "lives in", so selecting the right city requires the longer context.
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=8,
        n_embd=8,
        n_layer=1,
        n_head=1,
        initializer_range=0.0,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=None,
        eos_token_id=None,
    )
    model = GPT2LMHeadModel(config).eval()
    inputs = tokenizer(["Ada lives", "Ken lives"], return_tensors="pt")
    output = model.generate(
        **inputs,
        max_new_tokens=2,
        num_beams=num_beams,
        renormalize_logits=True,
        logits_processor=[reloaded.logits_processor()],
    )
    assert output.tolist() == tokenizer(texts)["input_ids"]


def test_reject_remapped_token_ids(tmp_path):
    adapter = EngramAdapter.fit_texts(["Ada lives in Paris"], make_tokenizer())
    adapter.save_pretrained(tmp_path)
    with pytest.raises(ValueError):
        EngramAdapter.from_pretrained(tmp_path, tokenizer=make_tokenizer("Tokyo Paris"))


def test_scores_preserve_masks_unknown_context_and_padding():
    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=5)
    inputs = torch.tensor([[1, 2], [1, 2], [2, 1]])
    assert adapter.lookup(inputs[0]) == adapter.lookup([1, 2])
    scores = torch.arange(24, dtype=torch.float16).reshape(3, 8)
    scores[1, 3] = -torch.inf
    original = scores.clone()
    result = adapter.logits_processor()(inputs, scores)
    assert result.dtype == original.dtype
    assert result.device == original.device
    assert result[0, 3] > original[0, 3]
    assert (result != original).sum() == 1
    assert torch.equal(scores, original)
    assert torch.equal(adapter.logits_processor(strength=0)(inputs, scores), original)


def test_reject_small_model_vocab():
    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=5)
    with pytest.raises(ValueError):
        adapter.logits_processor()(torch.tensor([[1, 2]]), torch.zeros(1, 4))


@pytest.mark.parametrize("strength", [-1, float("nan"), float("inf")])
def test_reject_invalid_strength(strength):
    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=5)
    with pytest.raises(ValueError):
        adapter.logits_processor(strength=strength)
