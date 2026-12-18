"""Validate per-item evidence and rebuild the typeset results from CSV files."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "results"
PAPER = ROOT / "paper"
LABELS = {
    "base": "Frozen model",
    "mode": "Modal count",
    "native": "Sparse, 2--5",
    "long": "Sparse, 8--9",
    "suffix8": "Suffix export, rank 8",
    "prompt2": "Prompt export, rank 2",
    "prompt4": "Prompt export, rank 4",
    "prompt8": "Prompt export, rank 8",
    "grad_head": "Head LoRA, 100",
    "grad_long": "Head LoRA, 1,000",
    "grad_qv": "Q,V LoRA, 32",
}


def read(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def texrow(*cells):
    return " & ".join(str(x) for x in cells) + r" \\"


def edits():
    runs = defaultdict(dict)
    for row in read("edits"):
        runs[row["method"]][row["seed"]] = row
    assert set(runs) == set(LABELS)
    items = defaultdict(list)
    for row in read("predictions"):
        items[row["method"], row["seed"]].append(row)
    trained = {(r["method"], r["seed"]): float(r["seconds"]) for r in read("training")}
    accuracy, timing = [], []
    for key, title in LABELS.items():
        rows = list(runs[key].values())
        assert set(runs[key]) == {"11", "29", "47"}
        for run in rows:
            seed = run["seed"]
            cases = items[key, seed]
            baseline = items["base", seed]
            assert len(cases) == len(baseline) == 64
            for probe in ("replay", "prefix", "rewrite"):
                assert mean(p[probe] == p["target"] for p in cases) == float(run[probe])
            for probe in ("foil", "unseen_id"):
                flip = mean(p[probe] != b[probe] for p, b in zip(cases, baseline))
                assert flip == float(run[probe + "_flip"])
        if key in ("mode", "suffix8", "grad_head"):
            accuracy.append(r"\midrule")
        cols = ["replay", "prefix", "rewrite", "foil_flip", "unseen_id_flip", "wiki_flip"]
        values = [f"{100 * mean(float(r[c]) for r in rows):.1f}" for c in cols]
        nll = mean(float(r["wiki_nll"]) for r in rows)
        accuracy.append(texrow(title, *values, f"{nll:.3f}"))
        if key in ("base", "long", "mode"):
            continue
        elapsed = [
            trained[key, r["seed"]]
            if key.startswith("grad")
            else float(r["native_s"]) + float(r["export_s"] or 0)
            for r in rows
        ]
        size = median(int(r["bytes"]) for r in rows)
        error = (
            f"{100 * mean(float(r['rel_error']) for r in rows):.2f}"
            if rows[0]["rel_error"]
            else "---"
        )
        scores = [float(r["replay"]) * 100 for r in rows]
        timing.append(
            texrow(
                title,
                f"{median(elapsed):.4f}",
                f"{min(elapsed):.4f}--{max(elapsed):.4f}",
                f"{size:,}",
                error,
                f"{min(scores):.1f}--{max(scores):.1f}",
            )
        )
    return accuracy, timing


def scale():
    stats = []
    rows = read("scaling")
    for n in (500, 2000, 5000):
        group = [r for r in rows if int(r["n"]) == n]
        assert len(group) == 5
        r = group[0]
        vals = [float(a["fit_s"]) for a in group]
        stats.append(
            texrow(
                f"{n:,}",
                f"{int(r['tokens']):,}",
                f"{int(r['candidates']):,}",
                f"{int(r['nnz']):,}",
                f"{median(vals):.3f}",
                f"{min(vals):.3f}--{max(vals):.3f}",
                f"{int(r['bytes']) / 1e6:.3f}",
            )
        )
    return stats


def natural():
    grid = {(r["split"], float(r["l1"]), float(r["strength"])): r for r in read("wiki_sweep")}
    by_row = {
        (r["split"], float(r["l1"]), float(r["strength"]), int(r["row"])): float(r["nll"])
        for r in read("wiki_rows")
    }
    for key, r in grid.items():
        assert abs(mean(by_row[key + (i,)] for i in range(64)) - float(r["nll"])) < 1e-9
    best = min((k for k in grid if k[0] == "validation"), key=lambda k: float(grid[k]["nll"]))
    _, l1, strength = best
    test = grid["test", l1, strength]
    before = grid["test", l1, 0.0]
    delta = np.array(
        [by_row["test", l1, strength, i] - by_row["test", l1, 0.0, i] for i in range(64)]
    )
    ci = np.percentile(
        np.random.default_rng(42).choice(delta, (10000, 64)).mean(axis=1), [2.5, 97.5]
    )
    print(
        "Validation minimum",
        best,
        "test NLL difference",
        delta.mean(),
        "paired row bootstrap",
        ci,
        "improved rows",
        (delta < 0).sum(),
    )
    print("PPL", np.exp(float(before["nll"])), np.exp(float(test["nll"])))
    table = []
    for l, s, name in [
        (l1, 0.0, "Frozen"),
        (l1, strength, "Validation choice"),
        (0.05, 0.1, "Weaker update"),
        (0.05, 1.0, "Default"),
        (0.15, 1.0, "Higher penalty"),
    ]:
        valid, held = grid["validation", l, s], grid["test", l, s]
        table.append(
            texrow(
                name,
                f"{l:.2f}" if s else "---",
                f"{s:g}",
                f"{float(valid['nll']):.4f}",
                f"{float(held['nll']):.4f}",
                f"{100 * float(held['top1']):.2f}",
                f"{100 * float(held['changed']):.2f}",
            )
        )
    lines = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize]"]
    for column, field, bottom, top, ticks, title, factor in [
        (0, "nll", 4.0, 6.5, [4, 4.5, 5, 5.5, 6, 6.5], "Mean NLL (nats per token)", 1),
        (8.05, "top1", 25.5, 29.0, [26, 27, 28, 29], r"Top-1 accuracy (\%)", 100),
    ]:

        def point(s, value, offset=column, low=bottom, high=top):
            return f"({offset + 0.68 + 6.3 * s:.4f},{(value - low) * 3.45 / (high - low):.4f})"

        lines.append(
            rf"\node[anchor=west,ink,font=\sffamily\bfseries\small] at ({column + 0.1},3.94) {{{title}}};"
        )
        for tick in ticks:
            lines.append(rf"\draw[line] {point(0, tick)} -- {point(1, tick)};")
            lines.append(rf"\node[left,muted] at {point(0, tick)} {{{tick:g}}};")
        for strength_val in (0.0, 0.1, 0.25, 0.5, 1.0):
            lines.append(
                rf"\node[below,muted] at {point(strength_val, bottom)} {{{strength_val:g}}};"
            )
        lines.append(
            rf"\node[below] at ({column + 3.83},-.44) {{Correction strength $\gamma$}};"
        )
        for l, color, style in [
            (0.01, "ink", "solid"),
            (0.05, "teal", "dashed"),
            (0.15, "rust", "densely dotted"),
        ]:
            coords = [
                point(s, factor * float(grid["test", l, s][field]))
                for s in (0.0, 0.1, 0.25, 0.5, 1.0)
            ]
            lines.append(
                rf"\draw[{color},{style},line width=1.0pt] " + " -- ".join(coords) + ";"
            )
            for pos in coords:
                lines.append(rf"\fill[{color}] {pos} circle[radius=1.5pt];")
    for x, l, col, style in [
        (3.2, "0.01", "ink", "solid"),
        (6.7, "0.05", "teal", "dashed"),
        (10.2, "0.15", "rust", "densely dotted"),
    ]:
        lines.append(
            rf"\draw[{col},{style},line width=1.2pt] ({x},-1.23) -- ({x + 0.83},-1.23) node[right] {{$\lambda={l}$}};"
        )
    lines.append(r"\end{tikzpicture}")
    return table, lines


def retrieval():
    """Verify all stored token decisions and aggregate equally across templates."""
    truth = {
        (r["seed"], int(r["office"])): int(r["target"])
        for r in read("predictions")
        if r["method"] == "base"
    }
    results = {}
    for suite, prefix in [("A", ""), ("B", "challenge_")]:
        by_family = {}
        for r in read(prefix + "paraphrase_ids"):
            k = (r["split"], r["family"], r["seed"], r["method"])
            by_family[k] = ([int(t) for t in r["top_ids"].split()], r["hit_mask"])
        groups = defaultdict(list)
        for r in read(prefix + "paraphrases"):
            split, family, seed, method = r["split"], r["family"], r["seed"], r["method"]
            top, mask = by_family[split, family, seed, method]
            ref = by_family[split, family, seed, "base"][0]
            assert len(top) == len(mask) == 64
            assert sum(int(i) for i in mask) / 64 == float(r["hit"])
            assert mean(t != b for t, b in zip(top, ref)) == float(r["changed"])
            if r["positive"] == "1":
                assert mean(t == truth[seed, i] for i, t in enumerate(top)) == float(
                    r["correct"]
                )
            groups[method, split].append(r)
        for method in ("native", "semantic", "aliases", "contrast"):
            if method == "contrast" and suite == "A":
                continue
            pos, neg = groups[method, "positive"], groups[method, "negative"]
            assert len(pos) == len(neg) == 18
            scores = [
                100 * mean(float(r[field]) for r in entries)
                for entries, field in [
                    (pos, "correct"),
                    (neg, "changed"),
                    (pos, "hit"),
                    (neg, "hit"),
                ]
            ]
            results[suite, method] = scores
            print(suite, method, "accuracy, flips, positive hits, negative hits", scores)
    table = []
    for method, label in [
        ("native", "Suffix only"),
        ("semantic", "Semantic"),
        ("aliases", "Two aliases"),
        ("contrast", "Expanded + negatives"),
    ]:
        cells = []
        for suite in ("A", "B"):
            vals = results.get((suite, method))
            cells.extend([f"{vals[i]:.1f}" for i in (0, 1, 2)] if vals else ["---"] * 3)
        table.append(texrow(label, *cells))
    return table


def main():
    acc, cost = edits()
    wiki, graph = natural()
    lines = ["% Generated from benchmarks/results by benchmarks/report.py."]
    for name, source, field, factor, digits in [
        ("MatchedReplay", "matched", "replay", 100, 1),
        ("AnchorReplay", "anchors", "replay", 100, 1),
        ("AnchorFlip", "anchors", "wiki_flip", 100, 1),
        ("AnchorNll", "anchors", "wiki_nll", 1, 3),
    ]:
        rows = read(source)
        assert len(rows) == 3
        value = factor * mean(float(r[field]) for r in rows)
        lines.append("\\newcommand{\\" + name + "}{" + f"{value:.{digits}f}" + "}")
    for name, block in [
        ("AccuracyRows", acc),
        ("CostRows", cost),
        ("ScaleRows", scale()),
        ("WikiRows", wiki),
        ("WikiPlot", graph),
        ("RetrievalRows", retrieval()),
    ]:
        lines.extend(["\\newcommand{\\" + name + "}{%", *block, "}"])
    (PAPER / "metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
