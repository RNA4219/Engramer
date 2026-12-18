"""Online updates versus batch fit; intermediate intervention on SmolLM2."""

import tempfile
from time import perf_counter

import torch
from common import load, wiki_ids
from edits import QUERIES, data, encode, write_table
from torch.nn.functional import cross_entropy

from engramer import EngramAdapter, OnlineMemory, SSDMemory, intermediate_memory


@torch.no_grad()
def main():
    tok, model = load()
    x, y, docs = data(tok, 11)
    sequences = encode(tok, docs).tolist()
    with tempfile.TemporaryDirectory() as path:
        start = perf_counter()
        with OnlineMemory.create(path, vocab_size=len(tok)) as online:
            times = []
            for i in range(0, len(sequences), 8):
                tick = perf_counter()
                online.update(sequences[i : i + 8])
                times.append(perf_counter() - tick)
            online_total = perf_counter() - start
            batch_start = perf_counter()
            memory = EngramAdapter.fit(sequences, vocab_size=len(tok))
            batch_time = perf_counter() - batch_start
            assert all(online.lookup(p) == memory.lookup(p) for p in x.tolist())
        with SSDMemory.from_pretrained(path) as disk:
            assert all(disk.lookup(p) == memory.lookup(p) for p in x.tolist())
    write_table(
        "release002_online.csv",
        [
            {
                "documents": len(sequences),
                "updates": len(times),
                "online_s": online_total,
                "batch_s": batch_time,
                "max_update_s": max(times),
                "matched": len(x),
            }
        ],
    )
    wiki = wiki_ids(tok)
    foil = encode(tok, QUERIES["foil"])

    def predict(ids, all_positions=False):
        values = []
        for block in ids.split(8):
            logits = model(input_ids=block, use_cache=False).logits
            values.append(logits.flatten(0, 1) if all_positions else logits[:, -1])
        return torch.cat(values)

    base_start = perf_counter()
    base = predict(x)
    base_foil = predict(foil).argmax(1)
    base_wiki = predict(wiki[:, :-1], True)
    base_elapsed = perf_counter() - base_start
    rows = []
    # Strength 1 and 10 are exploratory additions after the initial 0.1 run.
    for layer, strength in [
        (None, 0),
        (14, 0.1),
        (29, 0.1),
        (14, 1),
        (29, 1),
        (14, 10),
        (29, 10),
    ]:
        start = perf_counter()
        if layer is None:
            replay, control, natural = base, base_foil, base_wiki
        else:
            with intermediate_memory(
                model, memory, model.model.layers[layer], strength=strength
            ):
                replay = predict(x)
                control = predict(foil).argmax(1)
                natural = predict(wiki[:, :-1], True)
        rows.append(
            {
                "layer": "base" if layer is None else layer,
                "strength": strength,
                "replay": float(replay.argmax(1).eq(y).double().mean()),
                "foil_flip": float(control.ne(base_foil).double().mean()),
                "wiki_flip": float(natural.argmax(1).ne(base_wiki.argmax(1)).double().mean()),
                "wiki_nll": float(cross_entropy(natural, wiki[:, 1:].flatten())),
                "seconds": base_elapsed if layer is None else perf_counter() - start,
            }
        )
        print(rows[-1], flush=True)
    write_table("release002_layer.csv", rows)


if __name__ == "__main__":
    main()
