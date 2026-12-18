"""Transformers integration, imported only when requested."""

import math

import torch
from transformers import LogitsProcessor

from .adapter import EngramAdapter


class EngramLogitsProcessor(LogitsProcessor):
    def __init__(self, adapter: EngramAdapter, strength: float):
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and non-negative")
        self.adapter = adapter
        self.strength = strength

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model output vocabulary is smaller than the adapter vocabulary")
        if self.strength == 0:
            return scores
        # Only copy the short suffix. Recompute from input_ids so reordered beams
        # and independent batch items never share mutable generation state.
        suffixes = input_ids[:, -self.adapter.config.max_order :].tolist()
        rows, tokens, deltas = [], [], []
        for row, suffix in enumerate(suffixes):
            updates = self.adapter.lookup(suffix)
            rows.extend([row] * len(updates))
            tokens.extend(updates)
            deltas.extend(updates.values())
        if not rows:
            return scores

        result = scores.clone()
        result[rows, tokens] += scores.new_tensor(deltas) * self.strength
        return result
