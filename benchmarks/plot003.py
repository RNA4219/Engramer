"""Plot the ver.0.03 measurements with standard Matplotlib bar charts."""

import argparse
import csv
import io
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "v003"
FIGURES = ROOT / "figures" / "v003"
METHODS = ("v002_gate", "v003_uncalibrated")
VERSIONS = ("ver.0.02", "ver.0.03")


def read_csv(path):
    with (DATA / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bars(ax, categories, values, ja, labels=VERSIONS):
    x = np.arange(len(categories))
    width = 0.37
    for i, (series, name) in enumerate(zip(values, labels, strict=True)):
        if len(series) != len(categories) or not all(0 <= v <= 100 for v in series):
            raise ValueError("Expected one percentage per category")
        rectangles = ax.bar(x + (i - 0.5) * width, series, width, label=name)
        numbers = [
            str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)).removesuffix(
                ".0"
            )
            for v in series
        ]
        ax.bar_label(rectangles, labels=numbers, padding=3)
    ax.set_xticks(x, categories)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("割合 (%)" if ja else "Rate (%)")


def confirmation(ja):
    rows = {r["method"]: r for r in read_csv("confirmation.csv") if r["language"] == "all"}
    keys = [
        ("correct_route", "positives"),
        ("top1", "positives"),
        ("false_accept", "negatives"),
        ("negative_flip", "negatives"),
    ]
    series = [[100 * int(rows[m][k]) / int(rows[m][n]) for k, n in keys] for m in METHODS]
    names = (
        ["検索正解率 ↑", "先頭トークン正解率 ↑", "誤受理率 ↓", "対象外の予測変更率 ↓"]
        if ja
        else [
            "Retrieval accuracy ↑",
            "First-token accuracy ↑",
            "False acceptance ↓",
            "Off-target changes ↓",
        ]
    )
    n = sum(int(rows[METHODS[0]][key]) for key in ("positives", "negatives"))
    fig, ax = plt.subplots(figsize=(9.6, 5.2), layout="constrained")
    bars(ax, names, series, ja)
    ax.set_title(
        f"Engramer 独立テスト（全{n}件）"
        if ja
        else f"Engramer independent evaluation ({n} questions)"
    )
    ax.legend(loc="upper right")
    return fig


def bilingual(ja):
    rows = {
        (r["suite"], r["method"]): r
        for r in read_csv("summary.csv")
        if r["memory"] == "uniform"
    }
    suites = ["original", "bilingual", "en", "ja"]
    names = ["論文", "日英", "英語", "日本語"] if ja else ["Original", "EN + JA", "EN", "JA"]
    titles = (
        ["検索正解率 ↑", "先頭トークン正解率 ↑", "誤受理率 ↓"]
        if ja
        else ["Retrieval accuracy ↑", "First-token accuracy ↑", "False acceptance ↓"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout="constrained")
    for ax, title, key in zip(
        axes, titles, ["route_pct", "top1_pct", "false_accept_pct"], strict=True
    ):
        series = [[float(rows[s, m][key]) for s in suites] for m in METHODS]
        bars(ax, names, series, ja)
        ax.set_title(title)
    axes[-1].legend(loc="upper right")
    fig.suptitle(
        "論文の再現と日英の開発用テスト（3シード平均）"
        if ja
        else "Original and bilingual development tests (mean over 3 seeds)"
    )
    return fig


def capitals(ja):
    data = json.loads((DATA / "capitals.json").read_text(encoding="utf-8"))["methods"]
    groups = [
        ("test", "owner_accuracy"),
        ("ja", "owner_accuracy"),
        ("en", "owner_accuracy"),
        ("test", "same_country_fpr"),
        ("test", "unregistered_fpr"),
    ]
    series = [
        [100 * data[m][g][k] for g, k in groups] for m in ("v002_calibrated", "v003_calibrated")
    ]
    labels = (
        [
            "検索正解率\n全体 ↑",
            "検索正解率\n日本語 ↑",
            "検索正解率\n英語 ↑",
            "誤受理率\n同一国の別質問 ↓",
            "誤受理率\n未登録国 ↓",
        ]
        if ja
        else [
            "Retrieval accuracy\nOverall ↑",
            "Retrieval accuracy\nJapanese ↑",
            "Retrieval accuracy\nEnglish ↑",
            "False acceptance\nSame country ↓",
            "False acceptance\nNew country ↓",
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    bars(ax, labels, series, ja)
    ax.set_title(
        "数字を使わない首都検索" if ja else "Capital city retrieval without numeric IDs"
    )
    ax.legend(loc="upper right")
    return fig


def continuation(ja):
    scores = [
        json.loads((DATA / folder / "multitoken.json").read_text(encoding="utf-8"))["scores"]
        for folder in (".", "strength15", "strength20")
    ]
    methods = ["v002_first", "v003_path"]
    legend = ["初手のみ", "継続補正"] if ja else ["First token only", "Full answer path"]
    titles = (
        ["3トークン完全一致率 ↑", "対象外の出力変更率 ↓"]
        if ja
        else ["Three-token exact match ↑", "Off-target changes ↓"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    for ax, title, (split, key) in zip(
        axes, titles, [("heldout", "exact"), ("negative", "changed_vs_base")], strict=True
    ):
        series = [[100 * d[m][split][key] for d in scores] for m in methods]
        bars(ax, ["1.0", "1.5", "2.0"], series, ja, legend)
        ax.set_xlabel("補正強度" if ja else "Correction strength")
        ax.set_title(title)
    axes[1].legend(loc="upper right")
    fig.suptitle(
        "複数トークン生成（強度1.5と2.0は事後検証）"
        if ja
        else "Multi-token generation (strengths 1.5 and 2.0 tested post hoc)"
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check PNGs with the same renderer and fonts."
    )
    parser.add_argument("--lang", choices=["en", "ja", "both"], default="en")
    args = parser.parse_args()
    if not args.check:
        FIGURES.mkdir(parents=True, exist_ok=True)
    langs = ("en", "ja") if args.lang == "both" else (args.lang,)
    for lang in langs:
        plt.style.use("default")
        if lang == "ja":
            available = {f.name for f in font_manager.fontManager.ttflist}
            fonts = [
                "Noto Sans CJK JP",
                "Noto Sans JP",
                "IPAexGothic",
                "Yu Gothic",
                "Hiragino Sans",
                "Meiryo",
            ]
            font = next((f for f in fonts if f in available), None)
            if font is None:
                parser.error("Install Noto Sans CJK JP or select --lang en")
            plt.rcParams["font.family"] = font
        for plot in (confirmation, bilingual, capitals, continuation):
            fig = plot(lang == "ja")
            path = FIGURES / f"{plot.__name__}.{lang}.png"
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=180)
            plt.close(fig)
            if args.check:
                if not path.exists() or path.read_bytes() != buffer.getvalue():
                    raise SystemExit(f"Render differs: {path.name}")
            else:
                path.write_bytes(buffer.getvalue())
            print(path.name)


if __name__ == "__main__":
    main()
