"""CPU benchmark on deterministic, synthetic text. No language model is loaded."""

import argparse
import statistics
import tempfile
from pathlib import Path
from random import Random
from time import perf_counter

from transformers import AutoTokenizer

from engramer import EngramAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--documents", type=int, default=5000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--l1", type=float, default=0.05)
    args = parser.parse_args()
    if args.documents < 1 or args.runs < 1:
        parser.error("documents and runs must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = Random(42)
    texts = [
        f"The badge color for office {i:05d} at station {rng.randrange(100):02d} "
        f"is #{rng.randrange(16**6):06x}."
        for i in range(args.documents)
    ]

    elapsed = []
    for _ in range(args.runs):
        start = perf_counter()
        adapter = EngramAdapter.fit_texts(texts, tokenizer, l1=args.l1)
        elapsed.append(perf_counter() - start)

    # Audit the number of unique (context, target) pairs outside the timed region.
    ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    candidates = sum(
        len({tuple(doc[i - order : i + 1]) for doc in ids for i in range(order, len(doc))})
        for order in range(adapter.config.min_order, adapter.config.max_order + 1)
    )
    with tempfile.TemporaryDirectory() as tmp:
        start = perf_counter()
        adapter.save_pretrained(tmp)
        save_time = perf_counter() - start
        size = sum(path.stat().st_size for path in Path(tmp).iterdir())

    print(f"documents={len(ids):,} tokens={sum(map(len, ids)):,} vocab={len(tokenizer):,}")
    print(f"fit_texts incl. tokenization (s): {[round(x, 4) for x in elapsed]}")
    print(f"median={statistics.median(elapsed):.4f}s save={save_time:.4f}s bytes={size:,}")
    print(
        f"l1={args.l1} candidates={candidates:,} nnz={adapter.nnz:,} "
        f"pruned={1 - adapter.nnz / candidates:.1%} contexts={adapter.num_contexts:,}"
    )


if __name__ == "__main__":
    main()
