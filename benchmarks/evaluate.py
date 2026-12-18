"""Replay, context shifts, neighboring keys and held-out log loss after 64 edits."""

import copy
import json
import math
from collections import Counter, defaultdict
from time import perf_counter

import torch
from common import load, wiki_ids
from edits import QUERIES, SEEDS, data, encode, folder, size, write_table
from peft import PeftModel
from torch.nn.functional import cross_entropy

from engramer import EngramAdapter


def mode_table(sequences, vocab):
    """Unregularized frequency control, matched to the singleton L1 logit bonus."""
    counts = defaultdict(Counter)
    for ids in sequences:
        for end in range(2, len(ids)):
            for n in range(2, min(end, 5) + 1):
                counts[tuple(ids[end - n : end])][ids[end]] += 1
    boost = math.log(19 * (vocab - 1))

    def lookup(ids):
        for n in range(min(5, len(ids)), 1, -1):
            counter = counts.get(tuple(ids[-n:]))
            if counter:
                return {min(counter, key=lambda t: (-counter[t], t)): boost}
        return {}

    return lookup


def features(model, queries):
    # SmolLM2 frozen decoder states can be reused for all output-only methods.
    output = {}
    for key, ids in queries.items():
        states = []
        for batch in ids.split(8 if key == "wiki" else 32):
            h = model.model(input_ids=batch, use_cache=False).last_hidden_state
            states.append(h.flatten(0, 1) if key == "wiki" else h[:, -1])
        output[key] = torch.cat(states)
    return output


def contexts(queries):
    result = {k: v.tolist() for k, v in queries.items()}
    result["wiki"] = [seq[: i + 1] for seq in result["wiki"] for i in range(len(seq))]
    return result


def score(head, states, prompts, y, wiki_y, base=None, lookup=None):
    record, predictions = {}, {}
    for name, hidden in states.items():
        rows = []
        offset = 0
        for block in hidden.split(256):
            logits = head(block)
            if lookup:
                for i, prompt in enumerate(prompts[name][offset : offset + len(block)]):
                    for token, weight in lookup(prompt).items():
                        logits[i, token] += weight
            label = wiki_y if name == "wiki" else y
            loss = cross_entropy(logits, label[offset : offset + len(block)], reduction="none")
            rows.append((logits.argmax(1), loss))
            offset += len(block)
        prediction, nll = (torch.cat(column) for column in zip(*rows))
        predictions[name] = prediction
        if name in ("replay", "prefix", "rewrite"):
            record[name] = prediction.eq(y).double().mean().item()
            record[name + "_nll"] = nll.double().mean().item()
        if name in ("foil", "unseen_id", "wiki"):
            record[name + "_flip"] = (
                prediction.ne(base[name]).double().mean().item() if base else 0.0
            )
        if name == "wiki":
            record["wiki_nll"] = nll.double().mean().item()
    return record, predictions


def adapt(memory, model, x, seed, method):
    suffix = method == "suffix8"
    rank = 8 if suffix else int(method.removeprefix("prompt"))
    path = folder(method, seed)
    start = perf_counter()
    report = memory.save_lora_pretrained(
        path,
        model,
        rank=rank,
        calibration_ids=None if suffix else x.tolist(),
    )
    return {
        "export_s": perf_counter() - start,
        "calibrated": report.contexts,
        "rel_error": report.relative_error,
        "rank": report.rank,
        "bytes": size(path),
    }


@torch.no_grad()
def main():
    tok, model = load()
    queries = {k: encode(tok, rows) for k, rows in QUERIES.items()}
    wiki = wiki_ids(tok)
    queries["wiki"] = wiki[:, :-1]
    wiki_y = wiki[:, 1:].flatten()
    prompts = contexts(queries)
    frozen = features(model, queries)
    results, predictions = [], []
    for seed in SEEDS:
        x, y, docs = data(tok, seed)
        seqs = encode(tok, docs).tolist()
        start = perf_counter()
        memory = EngramAdapter.fit(seqs, vocab_size=len(tok))
        memory.save_pretrained(folder("native", seed))
        fit = perf_counter() - start
        long = EngramAdapter.fit(seqs, vocab_size=len(tok), min_order=8, max_order=9)
        lookup = {
            "native": memory.lookup,
            "long": long.lookup,
            "mode": mode_table(seqs, len(tok)),
        }
        base = None
        for kind in (
            "base",
            "mode",
            "native",
            "long",
            "suffix8",
            "prompt2",
            "prompt4",
            "prompt8",
            "grad_head",
            "grad_long",
            "grad_qv",
        ):
            record = {
                "seed": seed,
                "method": kind,
                "native_s": None,
                "export_s": None,
                "calibrated": None,
                "rel_error": None,
                "rank": None,
                "bytes": None,
            }
            states, head = frozen, model.lm_head
            if kind == "native":
                record.update(native_s=fit, bytes=size(folder("native", seed)))
            if kind.startswith(("suffix", "prompt")):
                record.update(adapt(memory, model, x, seed, kind), native_s=fit)
            if kind.startswith(("grad", "suffix", "prompt")):
                path = folder(kind, seed)
                adapted = PeftModel.from_pretrained(copy.deepcopy(model), str(path)).eval()
                head = adapted.get_output_embeddings()
                if kind == "grad_qv":
                    states = features(adapted.get_base_model(), queries)
                if kind.startswith("grad"):
                    record.update(rank=8, bytes=size(path))
                # Confirm cached scoring agrees with normal full-model inference.
                direct = adapted(input_ids=x[:3], use_cache=False).logits[:, -1]
                torch.testing.assert_close(
                    head(states["replay"][:3]), direct, atol=0.001, rtol=0.001
                )
            metrics, pred = score(head, states, prompts, y, wiki_y, base, lookup.get(kind))
            if kind == "base":
                base = pred
            if kind.startswith(("grad", "suffix", "prompt")):
                del adapted
            record.update(metrics)
            results.append(record)
            print(json.dumps(record), flush=True)
            for i, target in enumerate(y.tolist()):
                predictions.append(
                    dict(
                        seed=seed,
                        method=kind,
                        office=i,
                        target=target,
                        **{k: int(pred[k][i]) for k in QUERIES},
                    )
                )
            write_table("edits.csv", results)
        write_table("predictions.csv", predictions)


if __name__ == "__main__":
    main()
