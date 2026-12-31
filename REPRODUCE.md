# Reproduction instructions

Use Python 3.12 with the versions pinned in `requirements.txt`.
From the repository root on Linux:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For each workflow command in PowerShell, use
`& .\.venv\Scripts\python.exe` in place of `python`.

Acquire both inputs as documented in [data/README.md](data/README.md). Run
the [revision commands](README.md#reproduce-the-numerical-results) in order.
They save the rerun in a separate directory beside the checkout.

- The conventional-model commands fit the Workplace-Norms and ACN baselines
  and run the matched ACN forecast and interval comparisons.
- The graph run uses five seeds and 300-tree tabular comparators. It writes the
  predictions and protocol results needed for the paired, sensitivity, and
  additional graph comparisons.
- The rolling-origin audit uses six expanding training windows with three seeds
  per model.

For a quick integrity test, append `--quick` to the graph or conventional-model
command and choose a separate output directory. Use the full commands to compare
with the reported estimates.

Use the reference summaries and figures in the repository when citing the
revision. For a replication, keep the generated outputs and their run manifests
together. Compare the generated `audit_results.tex` with the copy in the journal
reproducibility archive. The README gives the input for the separate historical
EnergySAGE audit.
