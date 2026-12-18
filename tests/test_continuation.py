"""Offline tests of owner-bound, memory-supported continuation corrections."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from engramer import EngramAdapter, PromptIndex, SSDMemory


@pytest.fixture
def case():
    vocab = "[PAD] [UNK] city address of 01 02 is New North Town Bay rent"
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(vocab.split())}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", padding_side="left"
    )
    prompts = ["city of 01 is", "city of 02 is"]
    answers = tok(["New North Town", "New North Bay"], add_special_tokens=False).input_ids
    queries = ["02 address", "address of 01", "rent 01 is"]

    def embed(texts):
        return np.array([[1, 0] if "rent" not in t else [0, 1] for t in texts])

    index = PromptIndex.fit(prompts, tok, encoder=embed)
    # Both answers collide at the last step: the only suffix is "New North".
    docs = [p + a for p, a in zip(index.token_ids, answers)] + [tok.encode("New Town Bay")]
    memory = EngramAdapter.fit(docs, vocab_size=len(tok), min_order=2, max_order=2)
    return tok, index, memory, answers, tok(queries, padding=True, return_tensors="pt")


@pytest.mark.parametrize("beams", [1, 3])
def test_generation_bound_to_retrieved_owner(case, beams):
    tok, idx, memory, answers, batch = case
    proc = idx.logits_processor(memory, batch.input_ids, tokenizer=tok, answer_ids=answers)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tok),
            n_positions=12,
            n_embd=8,
            n_head=1,
            n_layer=1,
            initializer_range=0.0,
            pad_token_id=tok.pad_token_id,
            eos_token_id=None,
            bos_token_id=None,
        )
    ).eval()
    generated = model.generate(
        **batch,
        max_new_tokens=3,
        num_beams=beams,
        renormalize_logits=True,
        logits_processor=[proc],
    )
    assert generated[:2, -3:].tolist() == [answers[1], answers[0]]


@pytest.mark.parametrize("disk", [False, True])
def test_beams_masks_rejection_and_collision(tmp_path, case, disk):
    tok, idx, memory, answers, batch = case
    ids = batch.input_ids
    if disk:
        memory.save_ssd_pretrained(tmp_path)
        with SSDMemory.from_pretrained(tmp_path, tokenizer=tok) as db:
            proc = idx.logits_processor(db, ids, tokenizer=tok, answer_ids=answers)
    else:
        proc = idx.logits_processor(memory, ids, tokenizer=tok, answer_ids=answers)
    new, north, town = answers[0]
    bay = answers[1][-1]
    assert memory.lookup(ids[2])  # A rejected query would trigger ordinary suffix lookup.
    beams = ids[[1, 0, 2, 1, 0, 0]].clone()
    beams[-1, 0] = town  # Unbound prompt.
    suffix = torch.tensor([[new, north]] * len(beams))
    suffix[3, 0] = bay  # Earlier divergence, even though the last token agrees.
    prefix = torch.cat([beams, suffix], dim=1)
    scores = torch.zeros(len(beams), len(tok) + 2, dtype=torch.float16)
    scores[0, bay] = 100  # A large base preference must still win.
    scores[4, bay] = -torch.inf
    original = scores.clone()
    weights = memory.lookup([new, north])
    assert set(weights) == {town, bay}
    expected = scores.clone()
    expected[0, town] += weights[town]
    expected[1, bay] += weights[bay]
    assert torch.equal(proc(prefix, scores), expected)
    assert torch.equal(scores, original)
    assert torch.equal(proc(torch.cat([prefix, suffix[:, :1]], dim=1), scores), original)
    assert torch.equal(proc(beams, scores)[2], original[2])


def test_missing_path_stays_inactive_and_variable_lengths(case):
    tok, idx, memory, answers, batch = case
    new, north, town = answers[0]
    bay = answers[1][-1]
    paths = [[new], [new, town, bay]]
    assert town not in memory.lookup(idx.token_ids[1] + [new])
    assert bay in memory.lookup([new, town])  # Must not reactivate at this step.
    ids = batch.input_ids
    proc = idx.logits_processor(memory, ids, tokenizer=tok, answer_ids=paths)
    scores = torch.zeros(len(ids), len(tok))
    assert (proc(ids, scores)[:, new] > 0).tolist() == [True, True, False]
    for prefix in [[new], [new, town]]:
        extended = torch.cat([ids, torch.tensor([prefix] * len(ids))], dim=1)
        assert torch.equal(proc(extended, scores), scores)
    legacy = idx.logits_processor(memory, ids, tokenizer=tok)
    assert torch.equal(legacy(extended, scores), scores)
    no_support = idx.logits_processor(memory, ids, tokenizer=tok, answer_ids=[[north], [town]])
    assert torch.equal(no_support(ids, scores), scores)


@pytest.mark.parametrize(
    "paths", [[], [[1]], [[], [2]], [[1], [99]], [[-1], [2]], [[1.0], [2]], [1, 2]]
)
def test_invalid_paths(case, paths):
    tok, idx, memory, _, batch = case
    with pytest.raises(ValueError, match="answer_ids"):
        idx.logits_processor(memory, batch.input_ids, tokenizer=tok, answer_ids=paths)


def test_same_input_conflicting_later_tokens(case):
    tok, idx, memory, answers, batch = case
    with pytest.raises(ValueError, match="identical"):
        idx.logits_processor(
            memory,
            batch.input_ids[[0, 0]],
            tokenizer=tok,
            answer_ids=answers,
            texts=["address 01", "address 02"],
        )


def test_mixed_lengths_and_low_precision_overflow(case):
    tok, idx, memory, answers, batch = case
    ids = batch.input_ids
    new, north, _ = answers[0]
    paths = [[new], answers[1]]
    proc = idx.logits_processor(memory, ids, tokenizer=tok, answer_ids=paths)
    prefix = torch.cat([ids, torch.tensor([[new]] * len(ids))], dim=1)
    scores = torch.zeros(len(ids), len(tok), dtype=torch.float16)
    result = proc(prefix, scores)
    assert result[0, north] > 0
    assert torch.equal(result[1:], scores[1:])
    proc = idx.logits_processor(memory, ids, tokenizer=tok, strength=1e6, answer_ids=paths)
    scores[0, new] = -torch.inf
    assert torch.equal(proc(ids, scores), scores)
