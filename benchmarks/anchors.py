"""Post hoc diagnostics for matched suffixes and unmatched natural sequences."""

import copy
from time import perf_counter

import torch
from common import load, wiki_ids
from edits import QUERIES, SEEDS, data, encode, folder, size, write_table
from evaluate import contexts, features, score
from peft import PeftModel

from engramer import EngramAdapter


@torch.no_grad()
def main(matched=False):
    tok, model = load()
    queries = {k: encode(tok, rows) for k, rows in QUERIES.items()}
    test = wiki_ids(tok)
    queries["wiki"] = test[:, :-1]
    wiki_y = test[:, 1:].flatten()
    prompts = contexts(queries)
    frozen = features(model, queries)
    pool = wiki_ids(tok, split="train", n=256)[:, :9].tolist()
    rows = []
    for seed in SEEDS:
        x, y, _ = data(tok, seed)
        _, base = score(model.lm_head, frozen, prompts, y, wiki_y)
        memory = EngramAdapter.from_pretrained(folder("native", seed))
        negatives = [p for p in pool if not memory.lookup(p)][:128]
        assert len(negatives) == 128
        method = "matched8" if matched else "anchor8"
        calibration = x[:, -5:].tolist() if matched else x.tolist() + negatives
        assert all(
            memory.lookup(p) == memory.lookup(q) for p, q in zip(x.tolist(), calibration)
        )
        out = folder(method, seed)
        start = perf_counter()
        info = memory.save_lora_pretrained(out, model, rank=8, calibration_ids=calibration)
        elapsed = perf_counter() - start
        peft = PeftModel.from_pretrained(copy.deepcopy(model), str(out)).eval()
        head = peft.get_output_embeddings()
        metrics, prediction = score(head, frozen, prompts, y, wiki_y, base)
        reference = peft(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
        assert torch.equal(reference.argmax(1), prediction["replay"])
        row = {
            "seed": seed,
            "method": method,
            "calibrated": info.contexts,
            "seconds": elapsed,
            "rel_error": info.relative_error,
            "bytes": size(out),
            **metrics,
        }
        print(row, flush=True)
        rows.append(row)
        del peft
    write_table("matched.csv" if matched else "anchors.csv", rows)


if __name__ == "__main__":
    main()
    main(matched=True)
