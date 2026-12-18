"""Fixed study inputs. No training or evaluation split depends on predictions."""

import os
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
RESULTS = Path(__file__).resolve().parent / "results"


def load():
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .cpu()
        .eval()
    )
    return tokenizer, model


def wiki(split):
    path = hf_hub_download(
        "Salesforce/wikitext",
        f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=WIKI_REV,
        cache_dir=os.getenv("HF_DATASETS_PARQUET_CACHE"),
    )
    return pq.read_table(path, columns=["text"])["text"].to_pylist()


def wiki_ids(tokenizer, split="test", n=64):
    samples = []
    for line in wiki(split):
        ids = tokenizer.encode(line.strip(), add_special_tokens=False)
        if len(ids) >= 33:
            samples.append(ids[:33])
        if len(samples) == n:
            return torch.tensor(samples)
    raise ValueError("too few eligible WikiText rows")
