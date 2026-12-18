"""Balanced nonce facts and two gradient-trained PEFT comparison methods."""

import copy
import csv
import json
import random
from pathlib import Path
from time import perf_counter

import torch
from common import RESULTS, load
from peft import LoraConfig, get_peft_model
from torch.nn.functional import cross_entropy

SEEDS = (11, 29, 47)
COLORS = ["red", "green", "blue", "black", "yellow", "purple", "white", "orange"]
N = 64
TRAIN = [f"The badge for office {i:03d} is" for i in range(N)]
QUERIES = {
    "replay": TRAIN,
    "prefix": [f"According to the register, the badge for office {i:03d} is" for i in range(N)],
    "rewrite": [f"Office {i:03d} has a badge colored" for i in range(N)],
    "foil": [f"The rent for office {i:03d} is" for i in range(N)],
    "unseen_id": [f"The badge for office {i + 100:03d} is" for i in range(N)],
}
WORK = Path(__file__).resolve().parent / "work"


def encode(tok, texts):
    return torch.tensor(tok(texts, add_special_tokens=False)["input_ids"])


def data(tok, seed):
    labels = COLORS * (N // len(COLORS))
    random.Random(seed).shuffle(labels)
    x = encode(tok, TRAIN)
    y = encode(tok, [" " + c for c in labels])
    docs = [p + " " + c for p, c in zip(TRAIN, labels)]
    assert y.shape == (N, 1) and torch.equal(torch.cat((x, y), 1), encode(tok, docs))
    return x, y[:, 0], docs


def folder(method, seed):
    return WORK / f"{method}_{seed}"


def size(path):
    return sum(
        f.stat().st_size for f in path.iterdir() if f.suffix in {".json", ".safetensors"}
    )


def write_table(filename, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train(base, x, y, seed, method):
    """Fresh rank-8 LoRA per task. Cache features only for a frozen backbone."""
    torch.manual_seed(seed)
    head_only = method != "grad_qv"
    modules = ["lm_head"] if head_only else ["q_proj", "v_proj"]
    steps, lr = {"grad_qv": (32, 0.001), "grad_head": (100, 0.005), "grad_long": (1000, 0.005)}[
        method
    ]
    start = perf_counter()
    model = get_peft_model(
        base,
        LoraConfig(
            target_modules=modules,
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=8,
            lora_dropout=0.0,
        ),
    )
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    if head_only:
        with torch.no_grad():
            features = (
                base.model(input_ids=x, use_cache=False).last_hidden_state[:, -1].contiguous()
            )
            frozen_logits = base.lm_head.base_layer(features)
    curve = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        if head_only:
            # PEFT with alpha/r=1, no dropout and no bias. Cache the fixed summand.
            head = base.lm_head
            pred = frozen_logits + head.lora_B.default(head.lora_A.default(features))
        else:
            pred = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
        loss = cross_entropy(pred, y)
        loss.backward()
        opt.step()
        curve.append({"step": step + 1, "loss_before_step": loss.item()})
    out = folder(method, seed)
    model.save_pretrained(out, save_embedding_layers=False)
    seconds = perf_counter() - start
    info = {
        "method": method,
        "seed": seed,
        "steps": steps,
        "lr": lr,
        "seconds": seconds,
        "parameters": sum(p.numel() for p in params),
        "checkpoint_bytes": size(out),
    }
    return info, curve


def main():
    tok, model = load()
    WORK.mkdir(exist_ok=True)
    timings, curves, examples = [], [], []
    for seed in SEEDS:
        x, y, docs = data(tok, seed)
        examples.extend({"seed": seed, "office": i, "fact": doc} for i, doc in enumerate(docs))
        for method in ("grad_qv", "grad_head"):
            info, curve = train(copy.deepcopy(model), x, y, seed, method)
            print(json.dumps(info), flush=True)
            timings.append(info)
            curves.extend(dict(method=method, seed=seed, **row) for row in curve)
            write_table("training.csv", timings)
            write_table("learning_curves.csv", curves)
    write_table("facts.csv", examples)
    for seed in SEEDS:
        x, y, _ = data(tok, seed)
        info, curve = train(copy.deepcopy(model), x, y, seed, "grad_long")
        print(json.dumps(info), flush=True)
        timings.append(info)
        curves.extend(dict(method="grad_long", seed=seed, **row) for row in curve)
    write_table("training.csv", timings)
    write_table("learning_curves.csv", curves)


if __name__ == "__main__":
    main()
