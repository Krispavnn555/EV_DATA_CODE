# Reproduction instructions

The audited full runs used Python 3.12.13 on Linux with the versions pinned in
`requirements.txt`. From the package root:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Acquire both inputs as documented in `data/README.md`. Then execute the three
analyses in order.

## 1. Two-dataset decision-time and uncertainty audit

```bash
python code/run_analysis.py \
  --workplace-data data/station_data_dataverse.csv \
  --acn-summary data/acn_sessions.csv \
  --output-dir results
```

The full run uses base seed 20260819, five Workplace-Norms repeats, three ACN
repeats, and 180 trees per ensemble. It writes per-protocol and decision-time
metrics, paired tests, daily budget errors, split-conformal intervals, figures,
and `results/run_manifest.json`.

## 2. Bipartite graph audit

```bash
python code/run_graph_analysis.py \
  --workplace-data data/station_data_dataverse.csv \
  --output-dir results_graph
```

The full run uses seeds 20260820–20260824 and 300-tree tabular comparators. It
writes all per-session predictions; random, chronological, unseen-user, and
unseen-station metrics; selected epochs; graph split diagnostics; cold-start,
relationship-familiarity, and target-stratum summaries; cluster-bootstrap/Holm
tests; figures; and `results_graph/graph_run_manifest.json`. Test links and test
targets are never included in graph construction or history features.

## 3. Rolling-origin audit

```bash
python code/run_rolling_backtest.py \
  --workplace-data data/station_data_dataverse.csv \
  --output-dir results_rolling
```

This evaluates six expanding training windows (40%–90%) against the immediately
following nonoverlapping 10% block with three seeds per model. Outputs include
fold metrics, diagnostics, the rolling figure, and a software/input manifest.

For a one-repeat integrity test, append `--quick` to the graph or conventional
script and write to a separate output directory. Quick outputs are not used in
the paper.

## Document compilation

A TeX Live installation with `IEEEtran`, `latexmk`, BibTeX, and the standard
`ieeetr` bibliography style is required:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error editorial_audit.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error cover_letter.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error conference_extension_statement.tex
```

Each run manifest records the input SHA-256 digest, sample counts, fixed seeds,
operating-system information, and relevant package versions. Every numerical
table in the manuscript can be traced to a packaged CSV rather than a manually
edited spreadsheet.
