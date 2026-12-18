# Engramer

English · [日本語](README.ja.md) · [Research paper](paper/README.md) · [Benchmarks and raw results](benchmarks/README.md)

Engramer learns sparse next-token corrections from text on a CPU. It fits an L1-regularized multinomial logistic model for each token suffix. You can use the memory directly in Hugging Face Transformers, add semantic matching for reworded prompts, or approximate the memory with a standard PEFT LoRA.

| Use case | Interface | Behavior |
| --- | --- | --- |
| Predict a continuation after a familiar phrase | `EngramAdapter.logits_processor()` | Uses the longest matching suffix at every generation step. A miss leaves all scores unchanged. |
| Recognize reordered questions and synonyms | `PromptIndex.logits_processor()` | Selects a registered prompt by meaning and numeric identifiers. Only the first generated token gets a correction. |
| Deploy in a PEFT runtime | `EngramAdapter.save_lora_pretrained()` | Fits an approximate output-head LoRA with no backpropagation. Inference works without Engramer. |

The sparse fit needs only a tokenizer or token IDs. Semantic matching uses a separate frozen encoder. LoRA export needs a forward pass over calibration inputs with the base model. The [Engram paper](https://arxiv.org/abs/2601.07372) inspired the suffix lookup. Engramer applies corrections to output logits and leaves the Transformer's internal layers unchanged.

## Quick start

Run these commands from the repository root with Python 3.10 or later. The examples download public checkpoints on first use.

```bash
python -m pip install -e '.[hf]'
python examples/generate.py
python examples/paraphrase.py
```

### Answer a reworded prompt

This example registers two canonical prompts without the answers. The text used for fitting includes the answers. Each alias is another way to ask about the same record.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from engramer import EngramAdapter, MiniLMEncoder, PromptIndex

name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
prompts = ["The badge for office 042 is", "The badge for office 043 is"]
memory = EngramAdapter.fit_texts([prompts[0] + " green", prompts[1] + " red"], tok)

encoder = MiniLMEncoder()
index = PromptIndex.fit(
    prompts,
    tok,
    encoder=encoder,
    aliases={0: ["What color is the badge for office 042?"]},
    negatives=["How much is the rent for office 042?"],
)
memory.save_pretrained("./memory")
index.save_pretrained("./memory")

model = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True).eval()
inputs = tok("Office 042 has a badge colored", return_tensors="pt")
processor = index.logits_processor(memory, inputs.input_ids, tokenizer=tok)
out = model.generate(
    **inputs,
    logits_processor=[processor],
    do_sample=False,
    max_new_tokens=1,
    pad_token_id=tok.eos_token_id,
)
print(tok.decode(out[0, -1:]))  # green
```

Create a new processor for each input batch. For a chat prompt, pass `texts=[question]` to the processor so matching uses only the current question. Supply one string per batch item. The original input IDs still go to the causal model. An ambiguous or rejected query gets no correction. Combining this processor with the ordinary suffix processor can double the effect or defeat rejection.

The default [multilingual MiniLM encoder](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) requires a separate download of about 470 MB. It runs locally and accepts up to 128 encoder tokens per normalized question. You can supply a callable that maps a list of strings to a 2D NumPy embedding matrix. Use the same encoder and tokenizer when reloading. A custom encoder may expose a stable `fingerprint` string to validate its identity.

```python
memory = EngramAdapter.from_pretrained("./memory", tokenizer=tok)
index = PromptIndex.from_pretrained("./memory", tokenizer=tok, encoder=encoder)
print(index.match("Office 042 has a badge colored"))  # 0
```

The index compares normalized embeddings within buckets of identical numeric strings, preserving order and leading zeros. It accepts the best cosine similarity at or above `threshold=0.73` if it exceeds every other prompt's score by more than `margin=0.05`. Aliases for the same prompt do not compete. Negative examples can block a match. A matching number alone cannot distinguish a badge from its sleeve. Evaluate both missed matches and unintended answers on your own prompts.

### Use ordinary suffix lookup

For a UTF-8 corpus, use one document per line. Empty lines are ignored. The tokenizer must match the inference model.

```bash
printf '%s\n' 'The mascot of Blue Mountain is a penguin.' > facts.txt
python examples/train.py facts.txt ./facts-memory \
  --tokenizer HuggingFaceTB/SmolLM2-135M --min-order 2 --max-order 5 --l1 0.05
```

```python
memory = EngramAdapter.from_pretrained("./facts-memory", tokenizer=tok)
inputs = tok("The mascot of Blue Mountain is a", return_tensors="pt")
out = model.generate(
    **inputs,
    logits_processor=[memory.logits_processor(strength=1.0)],
    renormalize_logits=True,
    do_sample=False,
    max_new_tokens=3,
    pad_token_id=tok.eos_token_id,
)
print(tok.decode(out[0], skip_special_tokens=True))
```

If your application already runs a different LoRA, use its `PeftModel` as `model` above. You can also fit IDs without PyTorch using `python -m pip install -e .` and `EngramAdapter.fit([[1, 2, 3]], vocab_size=10)`. Supply unpadded sequences and keep the token mapping consistent.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `min_order` | 2 | Shortest suffix in tokens. Raise it to include the attribute as well as the identifier. |
| `max_order` | 5 | Longest stored suffix. Canonical prompts with identical final keys can collide even after successful semantic matching. |
| `min_count` | 1 | Minimum context support. Raise it to discard single observations. |
| `l1` | 0.05 | L1 penalty on the mean loss within each context. Must be strictly between 0 and 1. |
| `strength` | 1.0 | Multiplier at generation time. Zero disables updates. Try 0.1 for natural text and validate on held-out inputs. |

The correction for one observed continuation is about +13.75 logits with a 49,152-token vocabulary and the default penalty. Even a short key can strongly steer an answer. The processor reads a short suffix on the CPU at each step, which introduces synchronization on GPU workloads.

`engramer.safetensors` stores the sparse memory. Loading accepts a file, directory, or HF Hub repository ID with optional `revision` and `local_files_only`. The optional local `prompt_index.safetensors` stores original prompt IDs, numeric identifiers and vectors. Treat both files as sensitive when the training corpus is private.

## Export a PEFT LoRA

```bash
python -m pip install -e '.[peft]'
python examples/export_lora.py ./facts-memory ./lora \
  --model HuggingFaceTB/SmolLM2-135M --rank 8 \
  --try-prompt 'The mascot of Blue Mountain is a'
```

Export writes `adapter_config.json` and `adapter_model.safetensors`. The destination does not need the memory or prompt index. To choose the inputs for fitting, pass a text file with one calibration prompt per line via `--prompts`, or use the Python API.

```python
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True)
memory = EngramAdapter.from_pretrained("./facts-memory", tokenizer=tok)
report = memory.save_lora_pretrained(
    "./lora",
    base,
    rank=8,
    calibration_ids=tok(["The mascot of Blue Mountain is a"])["input_ids"],
)
print(report.rank, report.contexts, report.relative_error)
adapted = PeftModel.from_pretrained(base, "./lora").eval()
```

You may also use `base.load_adapter("./lora")` on a fresh base model. Export requires an unadapted, decoder-only causal model with a linear output head. Use tied-embedding adapters unmerged to avoid affecting the input embedding. The default calibration sample uses up to 256 stored suffixes with seed 0. The requested rank is capped by sample count, hidden width and number of active target columns. Unmatched calibration prompts have zero targets.

The LoRA approximates the memory with reduced-rank ridge regression. It can change predictions for unrelated inputs. Neither exact suffix lookup nor semantic routing is encoded in its weights. Check the saved adapter on both target prompts and negative controls, even if calibration error is low.

## Benchmarks

The [paper](paper/README.md) by **Okamoto hiroki** and the [reproduction guide](benchmarks/README.md) include controlled experiments on SmolLM2-135M, gradient-trained LoRA baselines, and a WikiText-2 evaluation. The measurements below use different tasks.

- **Fitting speed.** The median of five CPU fits was 0.55 seconds for 122,186 synthetic tokens including tokenization. This excludes model loading, index construction, export and inference.
- **Reworded prompts.** On set B, the two-alias index raised first-token accuracy from 20.7% to 83.3%. The change rate on unrelated questions also rose from 14.6% to 29.2%. Each group had six English templates, 64 office IDs and three label assignments.
- **LoRA export.** Rank-8 calibration on all 64 original prompts yielded 52.1% replay accuracy and changed 99.4% of top predictions on an unrelated 2,048-token sample. The direct lookup and a simple modal count control both achieved 100% replay.

Run the offline tests with `python -m pip install -e '.[test]'` followed by `python -m pytest -q`. The benchmark environment pins separate dependencies and model revisions.
