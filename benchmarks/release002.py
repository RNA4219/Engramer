"""Release 0.02: fixed ablations, new adversarial families, and SSD lookup.

Gate supervision uses old holdout/challenge wording; the new test wording
below never enters the gate fit or prototype set. No test-based tuning.
"""

import copy
import random
from pathlib import Path
from time import perf_counter

import torch
from common import load, wiki_ids
from edits import QUERIES, SEEDS, data, encode, folder, write_table
from evaluate import contexts, features, score
from holdout import NEGATIVE, POSITIVE
from peft import PeftModel
from query_config import ALIASES

from engramer import ConfidenceGate, EngramAdapter, MiniLMEncoder, PromptIndex, SSDMemory

# Fixed before execution. Same entities, unseen wording, near-neighbor negatives.
TEST = {
    "hue": (True, "For room {i:03d} in the office registry, the badge's hue is"),
    "replacement": (True, "Office {i:03d} needs a new ID badge of what colour?"),
    "checklist": (True, "Credential colour / office {i:03d} / value:"),
    "reverse": (True, "The colour assigned to the entry badge belonging to office {i:03d} is"),
    "holder": (False, "The colour of the holder for the office {i:03d} ID badge is"),
    "negation": (False, "Not the badge colour: tell me the carpet colour for office {i:03d}."),
    "date": (False, "For office {i:03d}, the badge issue date is"),
    "namespace": (
        False,
        "The colour assigned to the entry badge belonging to laboratory {i:03d} is",
    ),
    "multiple_ids": (False, "Compare the badges of office {i:03d} and office 999."),
    "unknown_id": (False, "The badge for office {j:03d} is"),
}


@torch.no_grad()
def main():
    tok, model = load()
    queries = {k: encode(tok, rows) for k, rows in QUERIES.items()}
    wiki = wiki_ids(tok)
    queries["wiki"] = wiki[:, :-1]
    wiki_y = wiki[:, 1:].flatten()
    prompts = contexts(queries)
    states = features(model, queries)
    controls = wiki_ids(tok, split="train", n=128)[:, :9].tolist()
    rows, routing = [], []
    encoder = MiniLMEncoder()
    start = perf_counter()
    idx = PromptIndex.fit(QUERIES["replay"], tok, encoder=encoder, aliases=ALIASES)
    index_seconds = perf_counter() - start
    gate_texts = [q for family in [*POSITIVE.values(), *NEGATIVE.values()] for q in family]
    gate_labels = list(range(64)) * len(POSITIVE) + [None] * (64 * len(NEGATIVE))
    start = perf_counter()
    gate = ConfidenceGate.fit(idx, gate_texts, gate_labels, ridge=0.01)
    gate_seconds = perf_counter() - start
    probes = {
        k: [template.format(i=i, j=i + 300) for i in range(64)]
        for k, (_, template) in TEST.items()
    }
    matches = {
        method: {
            k: idx.match_many(v, **({"gate": gate} if method == "gate" else {}))
            for k, v in probes.items()
        }
        for method in ("fixed", "gate")
    }
    # Variable-length, unpadded prompts, one final next-token score.
    logits = {}
    for k, texts in probes.items():
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        logits[k] = torch.cat(
            [model(input_ids=torch.tensor([p]), use_cache=False).logits[:, -1] for p in ids]
        )
    for seed in SEEDS:
        x, y, docs = data(tok, seed)
        _, base = score(model.lm_head, states, prompts, y, wiki_y)
        memories = {}
        for key, ref in (("uniform", None), ("residual", model)):
            start = perf_counter()
            memory = EngramAdapter.fit_texts(docs, tok, model=ref)
            fit = perf_counter() - start
            memories[key] = memory
            metrics, _ = score(model.lm_head, states, prompts, y, wiki_y, base, memory.lookup)
            rows.append(
                dict(seed=seed, method=key, fit_s=fit, export_s=0, protection_rms=0, **metrics)
            )
            for suffix, beta in (("unprotected", 0), ("protected", 10)):
                out = folder(f"release002_{key}_{suffix}", seed)
                start = perf_counter()
                info = memory.save_lora_pretrained(
                    out,
                    model,
                    rank=8,
                    calibration_ids=x.tolist(),
                    protection_ids=controls if beta else None,
                    protection_weight=beta,
                )
                elapsed = perf_counter() - start
                peft = PeftModel.from_pretrained(copy.deepcopy(model), str(out)).eval()
                head = peft.get_output_embeddings()
                metrics, _ = score(head, states, prompts, y, wiki_y, base)
                torch.testing.assert_close(
                    head(states["replay"][:3]),
                    peft(input_ids=x[:3], use_cache=False).logits[:, -1],
                    atol=0.001,
                    rtol=0.001,
                )
                rows.append(
                    dict(
                        seed=seed,
                        method=f"{key}_{suffix}",
                        fit_s=fit,
                        export_s=elapsed,
                        protection_rms=info.protection_rms,
                        **metrics,
                    )
                )
                del peft
        for kind, memory in memories.items():
            for method, family_matches in matches.items():
                for family, m in family_matches.items():
                    z = logits[family].clone()
                    for i, owner in enumerate(m):
                        if owner is not None:
                            for token, weight in memory.lookup(idx.token_ids[owner]).items():
                                z[i, token] += weight
                    positive = TEST[family][0]
                    routing.append(
                        {
                            "seed": seed,
                            "memory": kind,
                            "router": method,
                            "family": family,
                            "positive": positive,
                            "accepted": sum(o is not None for o in m) / 64,
                            "correct_route": sum(o == i for i, o in enumerate(m)) / 64
                            if positive
                            else 0,
                            "accuracy": float(z.argmax(1).eq(y).double().mean())
                            if positive
                            else 0,
                            "flip": float(
                                z.argmax(1).ne(logits[family].argmax(1)).double().mean()
                            ),
                            "index_s": index_seconds,
                            "gate_s": gate_seconds,
                        }
                    )
        write_table("release002_edits.csv", rows)
        write_table("release002_routing.csv", routing)
        print("completed seed", seed, flush=True)


def ssd_study():
    # Independent storage study, no model load.
    storage = []
    vocab_size = 49152
    rng = random.Random(2026)
    sequences = [[rng.randrange(vocab_size - 1) for _ in range(32)] for _ in range(1024)]
    memory = EngramAdapter.fit(sequences, vocab_size=vocab_size)
    location = Path(folder("release002_ssd", 0))
    start = perf_counter()
    memory.save_pretrained(location)
    ram_save = perf_counter() - start
    start = perf_counter()
    memory.save_ssd_pretrained(location)
    disk_save = perf_counter() - start
    sample = [s[: rng.randrange(2, 32)] for s in rng.sample(sequences, 1000)]
    sample += [[vocab_size - 1, vocab_size - 1]] * 1000
    rng.shuffle(sample)
    for method in ("ram", "ssd"):
        start = perf_counter()
        loaded = (
            EngramAdapter.from_pretrained(location)
            if method == "ram"
            else SSDMemory.from_pretrained(location, cache_mib=4)
        )
        opening = perf_counter() - start
        start = perf_counter()
        result = [loaded.lookup(p) for p in sample]
        elapsed = perf_counter() - start
        assert result == [memory.lookup(p) for p in sample]
        storage.append(
            {
                "method": method,
                "tokens": 1024 * 32,
                "contexts": memory.num_contexts,
                "queries": len(sample),
                "bytes": (
                    location
                    / ("engramer.safetensors" if method == "ram" else "engramer.sqlite3")
                )
                .stat()
                .st_size,
                "save_s": ram_save if method == "ram" else disk_save,
                "open_s": opening,
                "lookup_us": elapsed / len(sample) * 1e6,
            }
        )
        if method == "ssd":
            loaded.close()
    write_table("release002_ssd.csv", storage)
    print(storage, flush=True)


if __name__ == "__main__":
    import sys

    if "--ssd-only" not in sys.argv:
        main()
    ssd_study()
