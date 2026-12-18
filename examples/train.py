"""Train from a UTF-8 text file with one document per line."""

import argparse
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from engramer import EngramAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", required=True, help="local directory or HF model ID")
    parser.add_argument("--min-order", type=int, default=2)
    parser.add_argument("--max-order", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--l1", type=float, default=0.05)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    start = perf_counter()
    with args.corpus.open(encoding="utf-8") as f:
        adapter = EngramAdapter.fit_texts(
            (line.rstrip("\r\n") for line in f if line.strip()),
            tokenizer,
            min_order=args.min_order,
            max_order=args.max_order,
            min_count=args.min_count,
            l1=args.l1,
        )
    elapsed = perf_counter() - start
    adapter.save_pretrained(args.output)
    print(f"fit={elapsed:.3f}s contexts={adapter.num_contexts:,} nnz={adapter.nnz:,}")
    if not adapter.nnz:
        print("All coefficients are zero. Try reducing --l1.")


if __name__ == "__main__":
    main()
