"""Time the complete fit_texts path on reproducible synthetic text prefixes."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

from common import MODEL, REVISION
from edits import size, write_table
from transformers import AutoTokenizer

from engramer import EngramAdapter


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    rng = Random(42)
    docs = [
        f"The badge color for office {i:05d} at station {rng.randrange(100):02d} "
        f"is #{rng.randrange(16**6):06x}."
        for i in range(5000)
    ]
    results = []
    for n in (500, 2000, 5000):
        sample = docs[:n]
        ids = tok(sample, add_special_tokens=False)["input_ids"]
        candidates = sum(
            len({tuple(doc[i - k : i + 1]) for doc in ids for i in range(k, len(doc))})
            for k in range(2, 6)
        )
        for trial in range(5):
            start = perf_counter()
            memory = EngramAdapter.fit_texts(sample, tok)
            elapsed = perf_counter() - start
            with TemporaryDirectory() as tmp:
                start = perf_counter()
                memory.save_pretrained(tmp)
                save = perf_counter() - start
                record = {
                    "n": n,
                    "trial": trial,
                    "tokens": sum(map(len, ids)),
                    "candidates": candidates,
                    "nnz": memory.nnz,
                    "contexts": memory.num_contexts,
                    "fit_s": elapsed,
                    "save_s": save,
                    "bytes": size(Path(tmp)),
                }
            results.append(record)
            print(record, flush=True)
    write_table("scaling.csv", results)


if __name__ == "__main__":
    main()
