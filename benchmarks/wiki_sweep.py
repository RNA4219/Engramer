"""Teacher-forced WikiText-2 next-token evaluation of the native sparse memory.

CSV rates are fractions. NLL uses natural logs. Hit rate counts contexts with
nonzero coefficients before scaling, even for the strength-zero baseline.
"""

import csv
from collections import defaultdict
from time import perf_counter

import torch
from common import RESULTS, load, wiki, wiki_ids
from torch.nn.functional import cross_entropy

from engramer import EngramAdapter

L1_GRID = (0.01, 0.05, 0.15)
STRENGTHS = (0.0, 0.1, 0.25, 0.5, 1.0)


def train_rows(tokenizer, limit=100_000):
    """Read a fixed token budget, preserving row boundaries and cutting the last row."""
    lines = [line.strip() for line in wiki("train") if line.strip()]
    rows = []
    for start in range(0, len(lines), 128):
        batch = tokenizer(lines[start : start + 128], add_special_tokens=False)["input_ids"]
        for ids in batch:
            if ids:
                rows.append(ids[:limit])
                limit -= len(rows[-1])
                if not limit:
                    return rows
    raise ValueError("training split did not supply enough tokens")


def corrections(memory, inputs):
    """Index only the rows needing correction. Inputs exclude the final target."""
    hits, rows, tokens, weights = [], [], [], []
    for i, sequence in enumerate(inputs.tolist()):
        for t in range(len(sequence)):
            update = memory.lookup(sequence[: t + 1])
            if update:
                rows.extend([len(hits)] * len(update))
                tokens.extend(update)
                weights.extend(update.values())
                hits.append(i * len(sequence) + t)
    return hits, rows, tokens, torch.tensor(weights)


@torch.inference_mode()
def evaluate(model, ids, memories):
    """Run each input once and share the unmodified full-vocabulary logits."""
    blocks = defaultdict(list)
    for batch in ids.split(8):
        inputs = batch[:, :-1]
        targets = batch[:, 1:].reshape(-1)
        logits = model(input_ids=inputs, use_cache=False).logits.float().flatten(0, 1)
        base_nll = cross_entropy(logits, targets, reduction="none")
        base_top = logits.argmax(dim=1)
        for l1, memory in memories.items():
            hits, rows, tokens, weights = corrections(memory, inputs)
            eligible = torch.zeros_like(targets, dtype=torch.bool)
            eligible[hits] = True
            for strength in STRENGTHS:
                nll = base_nll.clone()
                top = base_top.clone()
                if hits and strength:
                    scored = logits[hits]
                    scored[rows, tokens] += strength * weights
                    nll[hits] = cross_entropy(scored, targets[hits], reduction="none")
                    top[hits] = scored.argmax(dim=1)
                metrics = torch.stack((nll, top == targets, top != base_top, eligible), dim=1)
                blocks[l1, strength].append(metrics.view(*inputs.shape, 4).double())
    return {key: torch.cat(parts) for key, parts in blocks.items()}


def save(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    tokenizer, model = load()
    model.eval()
    train = train_rows(tokenizer)
    memories, timings = {}, {}
    for l1 in L1_GRID:
        start = perf_counter()
        memories[l1] = EngramAdapter.fit(train, vocab_size=len(tokenizer), l1=l1)
        timings[l1] = perf_counter() - start

    summary, per_row = [], []
    for split in ("validation", "test"):
        ids = wiki_ids(tokenizer, split=split, n=64)
        if tuple(ids.shape) != (64, 33):
            raise ValueError("expected 64 rows of 33 tokens")
        for (l1, strength), metrics in evaluate(model, ids, memories).items():
            nll, top1, changed, hit_rate = metrics.mean(dim=(0, 1)).tolist()
            key = {"split": split, "l1": l1, "strength": strength}
            summary.append(
                dict(
                    **key,
                    train_tokens=sum(map(len, train)),
                    train_rows=len(train),
                    contexts=memories[l1].num_contexts,
                    nnz=memories[l1].nnz,
                    fit_s=timings[l1],
                    targets=metrics[:, :, 0].numel(),
                    hit_rate=hit_rate,
                    nll=nll,
                    top1=top1,
                    changed=changed,
                )
            )
            per_row.extend(
                dict(**key, row=i, nll=value)
                for i, value in enumerate(metrics[:, :, 0].mean(dim=1).tolist())
            )
            print(f"{split} l1={l1} strength={strength} nll={nll:.5f} top1={top1:.3%}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    save("wiki_sweep.csv", summary)
    save("wiki_rows.csv", per_row)


if __name__ == "__main__":
    main()
