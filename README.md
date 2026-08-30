# Decision-Time EV Session-Energy Prediction

Reproducibility package for the manuscript:

> **Decision-Time EV Session-Energy Prediction for Workplace Charging:  
> Temporal Shift, Entity Generalization, and Graph Learning**

This repository studies how accurately the energy delivered during an electric-
vehicle (EV) charging session can be predicted from information that is genuinely
available at the operational decision time. It evaluates conventional machine-
learning models and a bipartite user--station GraphSAGE model under random,
chronological, unseen-user, unseen-station, and rolling-origin tests.

The principal contribution is not a claim that a graph neural network always
outperforms tabular learning. Instead, the repository provides a leakage-controlled
framework for testing:

- when a session-energy prediction is operationally valid;
- how random splitting can overstate performance;
- whether a model generalizes to later periods and unseen entities;
- whether graph topology contributes information beyond user identity and strong
  tabular baselines;
- how prediction intervals behave under temporal and entity shift; and
- how errors change for cold-start, unfamiliar, and high-energy sessions.

## Main findings

- On the workplace dataset, Extra Trees obtains **1.973 kWh RMSE** under random
  splitting, **2.260 kWh** chronologically, and **2.939 kWh** for unseen users.
- CountSAGE obtains **2.238 kWh chronological RMSE**, but is statistically
  indistinguishable from personalized Extra Trees at **2.239 kWh**.
- Energy-weighted edges and a degree-preserving shuffled-graph control do not
  support a claim of universal topology superiority.
- On screened ACN-Data sessions, adding the first five minutes of meter telemetry
  reduces chronological Extra-Trees RMSE from **12.552 to 11.081 kWh**.
- Nominal 90% split-conformal intervals under-cover in the chronological tests,
  showing that uncertainty calibration must also be monitored under drift.

These results should not be interpreted as validation of charging control, feeder
operation, voltage regulation, or energy allocation. The models produce uncertain
session-energy inputs that may be used by a separately validated scheduling or
control layer.

## Repository structure

```text
.
├── code/
│   ├── extract_acn_static.py       # ACN extraction and physical screening
│   ├── run_analysis.py             # Two-dataset and conformal analyses
│   ├── run_graph_analysis.py       # GraphSAGE and graph controls
│   ├── run_rolling_backtest.py     # Six rolling-origin evaluations
│   └── make_compact_figures.py     # Manuscript-ready vector figures
├── data/
│   └── README.md                   # Data sources, terms, and expected hashes
├── figures_compact/                # Generated compact PDF figures
├── results/                        # Conventional-model and uncertainty outputs
├── results_graph/                  # Graph predictions, controls, and statistics
├── results_rolling/                # Rolling-origin results
├── paper.tex / paper.pdf           # Eight-page IEEE journal manuscript
├── references.bib                  # Manuscript bibliography
├── literature_review_matrix.csv    # Structured literature benchmark
├── REPRODUCE.md                    # Complete reproduction commands
├── requirements.txt                # Audited Python environment
└── LICENSE                         # Code license
```

The repository also contains the cover letter, editorial audit, and conference-
extension statement used to prepare the journal submission. These files are
included for transparency; they are not required to run the experiments.

## Datasets

Two public data sources are evaluated independently.

### 1. Workplace-Norms

The workplace analysis uses 3,395 sessions from 85 users and 105 stations. Obtain
the dataset from the Harvard Dataverse deposit:

> M. C. Lawson, C. Z. Apablaza, and O. I. Asensio, *High-Resolution Electric
> Vehicle Charging Data from a Workplace Setting*, Harvard Dataverse.  
> DOI: [`10.7910/DVN/QF1PMO`](https://doi.org/10.7910/DVN/QF1PMO)

Place the input file at:

```text
data/station_data_dataverse.csv
```

### 2. ACN-Data static snapshot

The external validation uses 49,554 physically screened Level-2 sessions derived
from the public ACN static snapshot. The raw meter archive is not redistributed.
Follow [`data/README.md`](data/README.md) to acquire and screen it under the
provider's terms.

## Installation

Python 3.12 is recommended. From the repository root:

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduce the analyses

After placing the datasets as described above, run:

```bash
# Conventional models, decision-time ablations, and conformal intervals
python code/run_analysis.py \
  --workplace-data data/station_data_dataverse.csv \
  --acn-summary data/acn_sessions.csv \
  --output-dir results

# Bipartite GraphSAGE, matched MLP, shuffled topology, and cold-start tests
python code/run_graph_analysis.py \
  --workplace-data data/station_data_dataverse.csv \
  --output-dir results_graph

# Six expanding-window future tests
python code/run_rolling_backtest.py \
  --workplace-data data/station_data_dataverse.csv \
  --output-dir results_rolling

# Regenerate all compact manuscript figures from the archived CSV files
python code/make_compact_figures.py
```

For a faster integrity check, append `--quick` to `run_analysis.py` or
`run_graph_analysis.py` and use a separate output directory. Quick-run outputs
are not the results reported in the manuscript.

See [`REPRODUCE.md`](REPRODUCE.md) for the full commands, seeds, expected outputs,
and document-compilation instructions.

## Experimental safeguards

The implementation enforces the following conditions:

1. Preprocessing, categorical encoding, imputation, scaling, user/station history,
   and graph construction are fitted only on the outer-training partition.
2. Test links and test targets never enter the training graph.
3. Realized charging duration, departure time, payment, and other post-session
   fields are treated only as a nondeployable oracle.
4. Neural epoch selection uses an inner validation split matched to the outer
   protocol.
5. User-clustered bootstrap intervals and Holm-adjusted tests avoid treating
   repeated sessions or training seeds as independent observations.
6. Run manifests record input hashes, sample counts, seeds, software versions,
   and platform information.

## Compile the manuscript

A TeX Live distribution with BibTeX and `latexmk` is recommended:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
```

The supplied source compiles to an eight-page IEEE double-column manuscript with
six numbered figures containing eleven analytical panels, two compact tables,
and a leakage-controlled evaluation algorithm.

## Citation

The journal manuscript is currently under submission. Until its archival citation
is available, please cite this repository and the related conference paper. The
BibTeX record below should be updated after publication:

```bibtex
@unpublished{inala2026decisiontime,
  author = {Inala, Krishna Pavan and Narayanan, Kaustubh Lakshmi and
            Sah, Bikash and Srujana, Kongoti and Sravya, Gouraiahgari and
            Akshitha, Gadikoppula},
  title  = {Decision-Time EV Session-Energy Prediction for Workplace Charging:
            Temporal Shift, Entity Generalization, and Graph Learning},
  note   = {Manuscript under submission, 2026}
}
```

## Data, licensing, and responsible use

- Source code in this repository is distributed under the terms in [`LICENSE`](LICENSE).
- Third-party datasets retain their original ownership, licenses, and access terms.
- ACN raw meter archives are intentionally not redistributed.
- Anonymized user and station identifiers must not be used for re-identification.
- Reported results apply to the evaluated datasets and protocols; they should not
  be generalized to charging control or grid operation without additional testing.

## Contact

For questions about the repository or manuscript, please contact the corresponding
author listed in `paper.tex`.
