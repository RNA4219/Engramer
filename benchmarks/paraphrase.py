"""Fixed retrieval rule on development probes and independent template families."""

from time import perf_counter

import torch
from common import load
from edits import QUERIES, SEEDS, TRAIN, data, folder, size, write_table
from holdout import NEGATIVE, POSITIVE
from query_config import ALIASES, MARGIN, THRESHOLD

from engramer import EngramAdapter, MiniLMEncoder, PromptIndex


@torch.inference_mode()
def main(second=False):
    tok, model = load()
    encoder = MiniLMEncoder()
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    indices, index_stats = {}, []
    methods = {"semantic": {}, "aliases": {"aliases": ALIASES}}
    suites = [("original", QUERIES), ("positive", POSITIVE), ("negative", NEGATIVE)]
    prefix = ""
    if second:
        import challenge

        prefix = "challenge_"
        suites = [("positive", challenge.POSITIVE), ("negative", challenge.NEGATIVE)]
        methods["contrast"] = {
            "aliases": {i: ALIASES[i] + [ts[i] for ts in POSITIVE.values()] for i in range(64)},
            "negatives": [q for ts in NEGATIVE.values() for q in ts],
        }
    for kind, options in methods.items():
        start = perf_counter()
        index = PromptIndex.fit(TRAIN, tok, encoder=encoder, **options)
        path = folder(prefix + kind, "index")
        index.save_pretrained(path)
        seconds = perf_counter() - start
        indices[kind] = PromptIndex.from_pretrained(path, tokenizer=tok, encoder=encoder)
        index_stats.append({"method": kind, "build_save_s": seconds, "bytes": size(path)})
    write_table(prefix + "index.csv", index_stats)
    adapters = {
        s: EngramAdapter.from_pretrained(folder("native", s), tokenizer=tok) for s in SEEDS
    }
    answers = {s: data(tok, s)[1] for s in SEEDS}
    summary, detail = [], []
    for split, templates in suites:
        for family, texts in templates.items():
            assert len(texts) == 64
            positive = split == "positive" or (
                split == "original" and family in ("prefix", "replay", "rewrite")
            )
            enc = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
            ids = enc.input_ids
            logits = torch.cat(
                [
                    model(
                        input_ids=x, attention_mask=m, use_cache=False, logits_to_keep=1
                    ).logits[:, -1]
                    for x, m in zip(ids.split(16), enc.attention_mask.split(16))
                ]
            )
            frozen = logits.argmax(1)
            for method in ("base", "native", *indices):
                runs = []
                for seed, memory in adapters.items():
                    out = logits
                    if method == "native":
                        out = memory.logits_processor()(ids, logits)
                    elif method in indices:
                        proc = indices[method].logits_processor(
                            memory,
                            ids,
                            tokenizer=tok,
                            texts=texts,
                            threshold=0.65 if method == "contrast" else THRESHOLD,
                            margin=0.03 if method == "contrast" else MARGIN,
                        )
                        out = proc(ids, logits)
                    top = out.argmax(1)
                    hit = (out != logits).any(1)
                    acc = (top == answers[seed]).double().mean().item() if positive else None
                    changed = (top != frozen).double().mean().item()
                    runs.append(
                        {
                            "split": split,
                            "family": family,
                            "method": method,
                            "seed": seed,
                            "positive": int(positive),
                            "correct": acc,
                            "changed": changed,
                            "hit": hit.double().mean().item(),
                        }
                    )
                    # For each family retain predictions and intervention masks as integer arrays.
                    detail.append(
                        {
                            "split": split,
                            "family": family,
                            "method": method,
                            "seed": seed,
                            "top_ids": " ".join(map(str, top.tolist())),
                            "hit_mask": "".join(map(str, hit.int().tolist())),
                        }
                    )
                summary.extend(runs)
                print(
                    split,
                    family,
                    method,
                    "correct" if positive else "flipped",
                    sum(r["correct" if positive else "changed"] for r in runs) / len(runs),
                    "coverage",
                    runs[0]["hit"],
                    flush=True,
                )
            write_table(prefix + "paraphrases.csv", summary)
            write_table(prefix + "paraphrase_ids.csv", detail)


if __name__ == "__main__":
    main()
    main(second=True)
