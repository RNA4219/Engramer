# Engramer

**Okamoto hiroki** · English technical report · 18 December 2026

The [LaTeX manuscript](engramer.tex) uses the included [bibliography](references.bib), numerical tables, and vector graphics drawn directly in TikZ. The data and reproduction scripts are under [benchmarks](../benchmarks/README.md). This is a research draft. It has not been submitted or peer reviewed.

With TeX Live including the recommended fonts, extra LaTeX packages, science packages and TikZ, run from this directory

```bash
pdflatex -interaction=nonstopmode -halt-on-error engramer.tex
bibtex engramer
pdflatex -interaction=nonstopmode -halt-on-error engramer.tex
pdflatex -interaction=nonstopmode -halt-on-error engramer.tex
```

The resulting PDF is `engramer.pdf`. Recompiling does not require downloading models or rerunning the benchmark.
