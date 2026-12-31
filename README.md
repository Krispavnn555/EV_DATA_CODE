# 2026-ESC-0900, resubmission (31 December 2026)

The clean manuscript is main.tex, the marked copy is paper_marked.tex, the response is response.tex, and the supplementary tables and figure are supplement.tex. The figures are vector PDFs. The tables and in-text values in audit_results.tex are generated from the saved result CSV files.

Upload the PDF built from supplement.tex as a separate supplementary file with the manuscript and response. It contains Supplementary Tables S1–S7 and Supplementary Fig. S1.

## Build the PDFs

Both `main.tex` and `paper_marked.tex` are complete LaTeX documents with an explicit document class. To produce the marked PDF, select `paper_marked.tex` as the main document. The marked source is a snapshot of the same manuscript with the reviewer colours enabled. Apply future scientific edits consistently to the two sources.

Start a fresh LaTeX or Overleaf project using this ZIP. Select `main.tex` as the main document and use pdfLaTeX. All manuscript figures, table values and references are included. The verified page lengths are nine pages for `main.tex`, nine for `paper_marked.tex`, two for `supplement.tex` and six for `response.tex`.

Use TeX Live with pdfLaTeX, BibTeX and latexmk. Run the commands from this directory. Build the clean manuscript before the response to update its section, table, figure and page references. A separate response build can use the references from the verified clean manuscript in response_page_refs.tex.

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
    latexmk -pdf -interaction=nonstopmode -halt-on-error paper_marked.tex
    latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
    latexmk -pdf -interaction=nonstopmode -halt-on-error response.tex

## Obtain the input data

1. Retrieve station_data_dataverse.csv from the Workplace-Norms release (DOI 10.7910/DVN/QF1PMO, file 3998649). The input copy used here is also in the authors' [source repository](https://github.com/Kaustubh-77/EV_Energy-Consumption-Using-Predictive-Modelling). Its SHA-256 is 8b5f3655a24c586bb68ed79900201e7cbc50ffb68499fbbcce7cf382e3c376c1.
2. Obtain the [ACN static checkout](https://github.com/tongxin-li/ACN-Data-Static) at commit abb7cf15cc7108913e965d4375cc7270d532b65f under the provider's terms. The raw ACN meter files are retrieved from that source. The derived summary checksum below verifies the release and extraction.

## Reproduce the numerical results

Prepare a Python 3.12 environment and install requirements.txt. Commands below assume the inputs are in a local data directory. Graph results use the CPU build of PyTorch and deterministic algorithms.

    python code/extract_acn_static.py --repo data/ACN-Data-Static --output data/acn_sessions.csv --workers 6 --early-minutes 5
    sha256sum data/acn_sessions.csv
    python code/run_analysis.py --workplace-data data/station_data_dataverse.csv --output-dir results/workplace
    python code/run_analysis.py --acn-summary data/acn_sessions.csv --point-only --output-dir results/acn_points
    python code/rerun_acn_future.py --acn-summary data/acn_sessions.csv --point-results-dir results/acn_points --output-dir results/acn_revision
    python code/run_graph_analysis.py --workplace-data data/station_data_dataverse.csv --output-dir results/graph
    python code/run_rolling_backtest.py --workplace-data data/station_data_dataverse.csv --output-dir results/rolling
    python code/paired_graph_audit.py --workplace-data data/station_data_dataverse.csv --predictions results/graph/graph_predictions.csv --output results/paired_graph.csv
    python code/run_noise_audit.py --workplace-data data/station_data_dataverse.csv --graph-results results/graph/graph_protocol_results.csv --output results/noise_audit.csv
    python code/audit_input_records.py --workplace-data data/station_data_dataverse.csv --acn-summary data/acn_sessions.csv --output results/input_integrity.csv
    python code/conference_catboost_check.py --workplace-data data/station_data_dataverse.csv --output results/conference_catboost.csv
    python code/graph_controls.py --workplace-data data/station_data_dataverse.csv --core-predictions results/graph/graph_predictions.csv --output-dir results/controls
    python code/make_audit_artifacts.py

The derived ACN summary SHA-256 is 32e3cbbc3cc6b5ca0207047c41e28f412c3455b14ef7e1862043f6cb7e07ebcc. The ACN commands re-estimate the arrival-context point forecasts for all three protocols, compare the five-minute update with arrival predictions on matched sessions, and recalibrate both interval tests.

The original EnergySAGE contrast quoted in the response can be recomputed from the submitted fixed-future predictions.

    python code/paired_graph_audit.py --original --workplace-data data/station_data_dataverse.csv --predictions results/submitted_workplace_future_graph.csv --output results/paired_graph_original_audit.csv

The CatBoost check crosses two information sets and two outer splits. It uses the same test rows for both information sets within a split and seed. The notebook settings keep the learner fixed. The journal experiment uses the public release and excludes the outer test from model fitting and selection.

The marked manuscript uses navy, dark green, and burgundy for edits addressing Reviewers 1, 2, and 3, respectively. The response's page numbers refer to the clean manuscript.
