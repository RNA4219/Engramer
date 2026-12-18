For ver.0.03 see [the benchmark figures and protocol](VER003.md). The commands below reproduce the archived report.

# Reproducing the Engramer report

The CSV files in [results](results) contain the measured runs. To validate the published aggregates and regenerate the LaTeX tables and plot from those files, use Python 3.12 and NumPy 2.3.5. From the project root run

```bash
python benchmarks/report.py
```

This step requires no model, network or GPU. The paper uses the results of the archived run. Regenerating the tables from a new experiment does not rewrite the interpretation or the numerical statements in the prose.

## Rerun the benchmarks

Run from a fresh copy to preserve the original measurements. The scripts overwrite CSV results and create temporary model adapters in `benchmarks/work/`. The study ran on CPU with four PyTorch threads. The first run requires read access to three public Hugging Face repositories and disk space for the packages and checkpoints. The source tree includes no model weights or WikiText text.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r benchmarks/requirements.txt -e .
bash benchmarks/run.sh
```

[common.py](common.py) fixes the revisions of [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) and [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). The environment variable `HF_DATASETS_PARQUET_CACHE` optionally selects a separate dataset cache. The model uses the ordinary HF cache. Set `HF_HUB_OFFLINE=1` if all files are already cached. PEFT can warn about tied output and input weights. This benchmark uses unmerged adapters.

| Step | Output CSV files and interpretation |
| --- | --- |
| [edits.py](edits.py) | `facts` holds the synthetic statements. `training` has timings through serialization. `learning_curves` holds loss before each update. The long head run restarts with the same seed. |
| [wiki_sweep.py](wiki_sweep.py) | `wiki_sweep` contains means for all 30 split/grid settings. `wiki_rows` contains 64 row means per setting, each over 32 targets. |
| [evaluate.py](evaluate.py) | `edits` holds 11 methods × 3 seeds. `predictions` records one top token ID per prompt type, method, seed and office, with the target ID. The ID and foil controls have no labeled answer. |
| [scale.py](scale.py) | `scaling` contains 5 timings for each document count. The warmed tokenizer processes the text again in every timed call. |
| [anchors.py](anchors.py) | `anchors` adds unmatched training prompts. `matched` holds the target corrections fixed and uses the last five prompt tokens. These two checks were added after inspecting the main results. |
| [paraphrase.py](paraphrase.py) | Scores reworded prompts and negative controls on the two template sets described below. |
| [report.py](report.py) | Checks the per-prompt rates and per-row losses, recomputes the paired bootstrap, and writes legacy metrics.tex (not included in the current manuscript). |

## Reading the numbers

Rates in the CSVs are fractions, times are seconds, losses use natural logs, and sizes are bytes. The main timing table adds `native_s` and `export_s` per seed before taking the median. Time excludes model loading, tokenizer initialization, evaluation and model copying. Sparse fits in the edit experiment consume IDs. The separate scaling experiment measures `fit_texts` and includes tokenization. Memory export times vary with the number and lengths of prompts. Shared CPU load, library versions, and floating-point arithmetic can change the results.

The replay probes use associations that were available for fitting. Prompt-calibrated adapters also saw the replay prompts during conversion. The rewrite, prefix, attribute-foil and unseen-ID prompts were withheld. The natural-text control measures collateral changes, not a comprehensive evaluation of retained knowledge.

## Paraphrase evaluation

[paraphrase.py](paraphrase.py) reloads the native memories from the edit study. The prompt index uses [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42). This adds a separate encoder download of about 470 MB. The original rewrite served as a development probe. The additional templates are in [holdout.py](holdout.py) (set A) and [challenge.py](challenge.py) (set B). [query_config.py](query_config.py) fixes the first two aliases and thresholds. The exploratory contrast condition uses set A as additional supervision and is evaluated only on B.

Use the entries in `paraphrases.csv` and `challenge_paraphrases.csv` to inspect family-level scores. The corresponding `paraphrase_ids.csv` files store top token IDs and masks in office order. The two `index.csv` files record build and save time after encoder loading. The report checks rates against the saved predictions. Each template is weighted equally. The effective diversity of phrasings is much lower than the number of token-level decisions.

## Release ver.0.02

Run the additional studies independently of the earlier results:

```bash
python benchmarks/release002.py
python benchmarks/online_layer.py
python benchmarks/report002.py
```

The first script compares uniform and residual memory and protected/unprotected
rank-8 PEFT (128 independent WikiText training controls, weight 10). Gate
supervision uses the old holdout families, and new fixed probe families are
defined in the script; the test uses the same 64 synthetic entities, not
unseen facts. The routing gate shares a single fit across seeds, so routing
decisions repeat across seeds. The SSD study includes 1,000 valid hits and
1,000 valid unseen-key misses, uses a local filesystem and a 4 MiB SQLite page cache;
it is not a physical SSD cold-cache measurement. The second script measures
64 facts in eight online transactions and experimental decoder intervention
at layers 14/29 (0-based), on seed 11 only. Strengths 1 and 10 are exploratory
after the initial 0.1 run, not a blind test. Raw CSVs are retained in results/.
The report script regenerates the release table for the paper.
