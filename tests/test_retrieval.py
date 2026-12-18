"""Prompt routing tests with a local tokenizer and deterministic synonym vectors."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from engramer import EngramAdapter, PromptIndex

PROMPTS = ["badge room 007 is", "badge room 008 is"]


def encode(texts):
    # All rooms share a semantic vector, so the ID filter must disambiguate.
    def features(text):
        words = set(text.lower().split())
        return [bool(words & {"badge", "pass", "card"}), "rent" in words, 0.1]

    return np.array([features(text) for text in texts], dtype=np.float32)


@pytest.fixture
def tokenizer():
    vocab = "[PAD] [UNK] badge room is pass card color rent 007 008 7 red green"
    words = {word: i for i, word in enumerate(vocab.split())}
    backend = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def test_retrieval_guards(tokenizer):
    index = PromptIndex.fit(PROMPTS, tokenizer, encoder=encode)
    for text, expected in [
        ("007 room pass color", 0),
        ("008 room card color", 1),
        ("rent room 007 is", None),
        ("badge room 7 is", None),
        ("badge room 009 is", None),
        ("room badge", None),
        ("badge room 007 008", None),
    ]:
        assert index.match(text, threshold=0.6, margin=0.05) == expected

    tied = PromptIndex.fit([PROMPTS[0], "room 007 card color"], tokenizer, encoder=encode)
    assert tied.match("007 room pass color", threshold=0.6, margin=0.05) is None


def test_first_step_retrieval_after_reload(tmp_path, tokenizer):
    facts = [PROMPTS[0] + " red", PROMPTS[1] + " green"]
    memory = EngramAdapter.fit_texts(facts, tokenizer)
    index = PromptIndex.fit(PROMPTS, tokenizer, encoder=encode)
    index.save_pretrained(tmp_path)
    index = PromptIndex.from_pretrained(tmp_path, tokenizer=tokenizer, encoder=encode)
    texts = ["007 room pass color", "008 room card color", "rent room 007 is"]
    ids = tokenizer(texts, return_tensors="pt").input_ids
    assert not memory.lookup(ids[0])
    assert memory.lookup(ids[2])  # A rejected query would collide under ordinary suffix lookup.
    processor = index.logits_processor(
        memory, ids, tokenizer=tokenizer, threshold=0.6, margin=0.05, strength=0.5
    )

    beams = ids[[1, 1, 2, 2, 0, 0]]
    scores = torch.zeros(len(beams), len(tokenizer))
    expected = scores.clone()
    for i, canonical in [(0, PROMPTS[1]), (1, PROMPTS[1]), (4, PROMPTS[0]), (5, PROMPTS[0])]:
        ((target, delta),) = memory.lookup(tokenizer.encode(canonical)).items()
        expected[i, target] = delta * 0.5
    scores[0, tokenizer.convert_tokens_to_ids("green")] = -torch.inf
    expected[0, tokenizer.convert_tokens_to_ids("green")] = -torch.inf
    original = scores.clone()
    torch.testing.assert_close(processor(beams, scores), expected)
    torch.testing.assert_close(scores, original)
    extended = torch.cat((beams, beams[:, :1]), dim=1)
    torch.testing.assert_close(processor(extended, scores), original)


def test_aliases_group_by_prompt_and_preserve_number_keys(tokenizer):
    calls = []

    def encoder(texts):
        calls.append(texts)
        return encode(texts)

    idx = PromptIndex.fit(
        PROMPTS,
        tokenizer,
        encoder=encoder,
        aliases={0: ["007 card", "007 pass"], 1: ["008 card", "008 pass"]},
    )
    assert len(calls[0]) == 3  # repeated wording across IDs is encoded only once
    assert idx.match_many(["card ００７", "card 008", "card 005"]) == [0, 1, None]
    assert calls[-1] == ["card"]
    assert idx.match("card 009") is None
    assert len(calls) == 2
    with pytest.raises(ValueError, match="numbers"):
        PromptIndex.fit(PROMPTS, tokenizer, encoder=encode, aliases={0: ["008 card"]})


def test_same_id_different_attribute(tokenizer):
    index = PromptIndex.fit(["badge room 007", "rent room 007"], tokenizer, encoder=encode)
    assert index.match_many(["pass 007", "rent 007"]) == [0, 1]
    with pytest.raises(ValueError, match="threshold"):
        index.match("badge 007", threshold=1.1)


def test_negative_prototypes_abstain_after_roundtrip(tmp_path, tokenizer):
    idx = PromptIndex.fit(
        PROMPTS, tokenizer, encoder=encode, negatives=["rent room 007", "card room 008"]
    )
    idx.save_pretrained(tmp_path)
    restored = PromptIndex.from_pretrained(tmp_path, tokenizer=tokenizer, encoder=encode)
    # First input wins a negative, second ties one, third matches an unambiguous positive.
    assert restored.match_many(["rent 007", "badge 008", "badge 007"]) == [None, None, 0]


def test_non_numeric_prompts_and_wrong_tokenizer(tmp_path, tokenizer):
    index = PromptIndex.fit(["rent room", "badge room"], tokenizer, encoder=encode)
    assert index.match("room card color") == 1
    index.save_pretrained(tmp_path)
    tokenizer.add_tokens(["another"])
    with pytest.raises(ValueError, match="vocabulary"):
        PromptIndex.from_pretrained(tmp_path, tokenizer=tokenizer, encoder=encode)
