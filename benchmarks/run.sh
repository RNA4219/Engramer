#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python benchmarks/edits.py
python benchmarks/wiki_sweep.py
python benchmarks/evaluate.py
python benchmarks/scale.py
python benchmarks/anchors.py
python benchmarks/paraphrase.py
python benchmarks/report.py
