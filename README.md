# 2026-ESC-0900, resubmission (31 December 2026)

## Reference results

| Comparison | Reported RMSE |
| --- | ---: |
| Workplace Extra Trees, random / future / held-out user | 1.973 / 2.262 / 2.939 kWh |
| Workplace fixed-future CountSAGE / personalised Extra Trees | 2.291 / 2.246 kWh |
| ACN Extra Trees, arrival / five minutes, 9,837 matched future sessions | 12.551 / 11.149 kWh |

The reference ACN summaries are in `results/acn_revision/`. Figures 2–8 in
`figures_compact/` are the figures for this revision. The August graph and
rolling outputs are under `results_graph/` and `results_rolling/`.

## Obtain the input data

1. Retrieve station_data_dataverse.csv from the Workplace-Norms release (DOI 10.7910/DVN/QF1PMO, file 3998649). The input copy used here is also in the authors' [source repository](https://github.com/Kaustubh-77/EV_Energy-Consumption-Using-Predictive-Modelling). Its SHA-256 is 8b5f3655a24c586bb68ed79900201e7cbc50ffb68499fbbcce7cf382e3c376c1.
2. Obtain the [ACN static checkout](https://github.com/tongxin-li/ACN-Data-Static) at commit abb7cf15cc7108913e965d4375cc7270d532b65f under the provider's terms. The raw ACN meter files are retrieved from that source. The derived summary checksum below verifies the release and extraction.

## Reproduce the numerical results

Prepare a Python 3.12 environment and install requirements.txt. Run the commands below from the repository root after following the [data instructions](data/README.md). The example paths place the inputs and rerun outputs beside the checkout. Graph results use the CPU build of PyTorch and deterministic algorithms.

    python code/extract_acn_static.py --repo ../EV_DATA_CODE_R1_data/ACN-Data-Static --output ../EV_DATA_CODE_R1_data/acn_sessions.csv --workers 6 --early-minutes 5
    python -c "import hashlib, sys; from pathlib import Path; print(hashlib.sha256(Path(sys.argv[1]).read_bytes().replace(b'\r\n', b'\n')).hexdigest())" ../EV_DATA_CODE_R1_data/acn_sessions.csv
    python code/run_analysis.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --output-dir ../EV_DATA_CODE_R1_run/results/workplace
    python code/run_analysis.py --acn-summary ../EV_DATA_CODE_R1_data/acn_sessions.csv --point-only --output-dir ../EV_DATA_CODE_R1_run/results/acn_points
    python code/rerun_acn_future.py --acn-summary ../EV_DATA_CODE_R1_data/acn_sessions.csv --point-results-dir ../EV_DATA_CODE_R1_run/results/acn_points --output-dir ../EV_DATA_CODE_R1_run/results/acn_revision
    python code/run_graph_analysis.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --output-dir ../EV_DATA_CODE_R1_run/results/graph
    python code/run_rolling_backtest.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --output-dir ../EV_DATA_CODE_R1_run/results/rolling
    python code/paired_graph_audit.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --predictions ../EV_DATA_CODE_R1_run/results/graph/graph_predictions.csv --output ../EV_DATA_CODE_R1_run/results/paired_graph.csv
    python code/run_noise_audit.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --graph-results ../EV_DATA_CODE_R1_run/results/graph/graph_protocol_results.csv --output ../EV_DATA_CODE_R1_run/results/noise_audit.csv
    python code/audit_input_records.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --acn-summary ../EV_DATA_CODE_R1_data/acn_sessions.csv --output ../EV_DATA_CODE_R1_run/results/input_integrity.csv
    python code/conference_catboost_check.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --output ../EV_DATA_CODE_R1_run/results/conference_catboost.csv
    python code/graph_controls.py --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --core-predictions ../EV_DATA_CODE_R1_run/results/graph/graph_predictions.csv --output-dir ../EV_DATA_CODE_R1_run/results/controls
    python code/make_audit_artifacts.py --results ../EV_DATA_CODE_R1_run/results --figures ../EV_DATA_CODE_R1_run/figures_compact --macros ../EV_DATA_CODE_R1_run/audit_results.tex

The derived ACN summary SHA-256 is 32e3cbbc3cc6b5ca0207047c41e28f412c3455b14ef7e1862043f6cb7e07ebcc. The ACN commands re-estimate the arrival-context point forecasts for all three protocols, compare the five-minute update with arrival predictions on matched sessions, and recalibrate both interval tests.

The original EnergySAGE contrast is a separate historical check. The journal
reproducibility archive supplies its input,
`results/submitted_workplace_future_graph.csv`. After extracting that archive
beside the checkout as `EV_DATA_CODE_R1_archive`, run:

    python code/paired_graph_audit.py --original --workplace-data ../EV_DATA_CODE_R1_data/station_data_dataverse.csv --predictions ../EV_DATA_CODE_R1_archive/results/submitted_workplace_future_graph.csv --output ../EV_DATA_CODE_R1_run/results/paired_graph_original_audit.csv

This check uses the predictions from the original submission. The revision
pipeline above generates its own predictions and paired comparisons.

The CatBoost check crosses two information sets and two outer splits. It uses the same test rows for both information sets within a split and seed. The notebook settings keep the learner fixed. The journal experiment uses the public release and excludes the outer test from model fitting and selection.
