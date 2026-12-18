"""L1 multinomial memory with frozen, suffix-conditioned reference logits."""

from __future__ import annotations

from itertools import groupby

import numpy as np


def solve_residual(logits, tokens, counts, l1):
    """Exact KKT solution for one shared reference distribution per context.

    Only observed target columns may change. Work in log space to avoid
    underflow for low-probability targets. No gradient through the base LM.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("expected finite reference logits")
    z = z - np.logaddexp.reduce(z)
    t = np.asarray(tokens, dtype=np.int64)
    f = np.asarray(counts, dtype=np.float64)
    f /= f.sum()
    lower, upper = np.maximum(f - l1, 0), f + l1
    with np.errstate(divide="ignore"):
        ll, lu = np.log(lower), np.log(upper)
    other = np.ones(len(z), dtype=bool)
    other[t] = False
    outside = np.logaddexp.reduce(z[other], initial=-np.inf)
    # log(a) normalizes p_i=clip(a*p0_i, f_i-l1, f_i+l1).
    # These brackets make every free probability respectively tiny or >=1.
    lo = min(-40.0, -40.0 - float(z.max()))
    hi = 40.0 - float(z.min())
    for _ in range(64):
        mid = (lo + hi) / 2
        p = np.clip(z[t] + mid, ll, lu)
        mass = np.logaddexp(np.logaddexp.reduce(p), outside + mid)
        if mass < 0:
            lo = mid
        else:
            hi = mid
    reference = z[t] + (lo + hi) / 2
    w = np.clip(reference, ll, lu) - reference
    w[np.abs(w) < 1e-10] = 0
    return w.astype(np.float32)


def fit_reference(table, model, vocab_size, l1, batch_size):
    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if getattr(model.config, "is_encoder_decoder", False):
        raise ValueError("expected a decoder-only causal LM")
    if model.get_input_embeddings().num_embeddings < vocab_size:
        raise ValueError("model vocabulary is smaller than memory vocabulary")
    device = model.get_input_embeddings().weight.device
    weights = {}
    training = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            for _, group in groupby(sorted(table, key=len), key=len):
                keys = list(group)
                for start in range(0, len(keys), batch_size):
                    rows = keys[start : start + batch_size]
                    logits = model(
                        input_ids=torch.tensor(rows, device=device), use_cache=False
                    ).logits[:, -1]
                    if logits.shape[-1] != vocab_size:
                        raise ValueError(
                            "residual fit requires model output size == vocab_size"
                        )
                    for key, z in zip(rows, logits.float().cpu().numpy()):
                        counts = table[key]
                        weights[key] = solve_residual(
                            z, list(counts), list(counts.values()), l1
                        )
    finally:
        for module, flag in training:
            module.training = flag
    return np.concatenate([weights[k] for k in table])
