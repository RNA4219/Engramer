"""Regenerate release LaTeX tables from the committed measured CSVs."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "results" / f"release002_{name}.csv").open() as file:
        return list(csv.DictReader(file))


def avg(rows, key):
    return mean(float(row[key]) for row in rows)


def main():
    edits = defaultdict(list)
    for row in read("edits"):
        edits[row["method"]].append(row)
    names = {
        "uniform": "Uniform memory",
        "residual": "Residual memory",
        "uniform_unprotected": "Uniform LoRA",
        "uniform_protected": "Uniform LoRA, protected",
        "residual_unprotected": "Residual LoRA",
        "residual_protected": "Residual LoRA, protected",
    }
    lines = [
        r"\subsection{Results}",
        r"\begingroup\smalltable",
        r"\begin{tabular}{lrrrr}\toprule",
        r"Method & Recall (\%) & Foil flip (\%) & Wiki flip (\%) & Wiki NLL \\ \midrule",
    ]
    for key, name in names.items():
        rows = edits[key]
        assert len(rows) == 3
        lines.append(
            f"{name} & {avg(rows, 'replay') * 100:.1f} & {avg(rows, 'foil_flip') * 100:.1f} & {avg(rows, 'wiki_flip') * 100:.1f} & {avg(rows, 'wiki_nll'):.3f} \\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}\endgroup",
        r"\par Three seeds; same SmolLM2 and WikiText-2 test slice as before. Protection uses 128 training-split anchors, $\beta=10$, rank 8. Lower natural-text interference comes at a substantial replay cost. The base NLL is 4.1825. Residual lookup improves natural-text loss relative to uniform memory, but worsens attribute-foil flips.",
        f"Mean fit times (excluding model load) were {avg(edits['uniform'], 'fit_s'):.3f} s for uniform memory and {avg(edits['residual'], 'fit_s'):.3f} s for residual memory. These are small edit workloads, not a large-corpus residual speed claim.",
        r"\subsubsection{Held-out wording and adversarial queries}",
        r"\begingroup\smalltable\begin{tabular}{lrrr}\toprule",
        r"Router & Positive accuracy (\%) & Negative accepted (\%) & Negative flip (\%) \\ \midrule",
    ]
    routing = read("routing")
    for method in ("fixed", "gate"):
        positive = [
            r
            for r in routing
            if r["memory"] == "residual" and r["router"] == method and r["positive"] == "True"
        ]
        negative = [
            r
            for r in routing
            if r["memory"] == "residual" and r["router"] == method and r["positive"] == "False"
        ]
        assert len(positive) == 12 and len(negative) == 18
        lines.append(
            f"{method} & {avg(positive, 'accuracy') * 100:.1f} & {avg(negative, 'accepted') * 100:.1f} & {avg(negative, 'flip') * 100:.1f} \\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}\endgroup",
        r"\par Four positive and six negative new wording families, 64 IDs, three assignments. Gate supervision comes from the earlier holdout templates; the test template text does not train the gate. Routing decisions are identical across assignments. The learned gate trades precision for recall and is not a successful reduction in adversarial false acceptance.",
        r"\subsubsection{Disk-backed storage and incremental updates}",
        r"\begingroup\smalltable\begin{tabular}{lrrrr}\toprule",
        r"Backend & MiB & Save (s) & Open (s) & Lookup ($\mu$s) \\ \midrule",
    ]
    storage = read("ssd")
    for row in storage:
        lines.append(
            f"{row['method']} & {int(row['bytes']) / 2**20:.2f} & {float(row['save_s']):.3f} & {float(row['open_s']):.3f} & {float(row['lookup_us']):.2f} \\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}\endgroup",
        f"\\par {int(storage[0]['tokens']):,} synthetic tokens, {int(storage[0]['contexts']):,} context rows, {storage[0]['queries']} mixed valid hits and unseen-key misses. SQLite cache 4 MiB; local filesystem and warm OS cache, not certified physical SSD throughput. All queried results matched RAM.",
    ]
    online = read("online")[0]
    lines += [
        f"Eight online transactions for 64 documents took {float(online['online_s']):.3f} s including creation, versus {float(online['batch_s']):.3f} s for RAM batch fit. All 64 final prompt lookups matched the batch result after reopening.",
        r"\subsubsection{Intermediate-layer intervention (exploratory)}",
        r"\begingroup\smalltable\begin{tabular}{lrrrrr}\toprule",
        r"Block & Strength & Recall (\%) & Foil flip (\%) & Wiki flip (\%) & Wiki NLL \\ \midrule",
    ]
    for row in read("layer"):
        lines.append(
            f"{row['layer']} & {row['strength']} & {float(row['replay']) * 100:.1f} & {float(row['foil_flip']) * 100:.1f} & {float(row['wiki_flip']) * 100:.1f} & {float(row['wiki_nll']):.3f} \\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}\endgroup",
        r"\par Seed 11 only. Strengths 1 and 10 were added after observing the 0.1 run. A layer insertion API is feasible, but the proxy does not guarantee recall or locality and the sweep is exploratory. No comparison with the internal Engram layer is claimed.",
    ]
    (ROOT.parent / "paper" / "release002_metrics.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
