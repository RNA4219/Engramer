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
        return self._apply(map(self.adapter.lookup, suffixes), scores)

    def _apply(self, corrections, scores):
        rows, tokens, deltas = [], [], []
        for row, updates in enumerate(corrections):
            rows.extend([row] * len(updates))
            tokens.extend(updates)
            deltas.extend(updates.values())
        if not rows:
            return scores

        result = scores.clone()
        result[rows, tokens] += scores.new_tensor(deltas) * self.strength
        return result


class PromptLogitsProcessor(EngramLogitsProcessor):
    """Exactly one routed correction. A rejected prompt always keeps the base scores."""

    def __init__(self, adapter, strength, width, updates):
        super().__init__(adapter, strength)
        self.width = width
        self.updates = updates

    def __call__(self, input_ids, scores):
        if input_ids.size(1) != self.width or not self.strength:
            return scores
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model vocabulary is smaller than the memory vocabulary")
        return self._apply((self.updates.get(tuple(p), {}) for p in input_ids.tolist()), scores)
