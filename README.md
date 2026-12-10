# LANL Multi-Source Anomaly Detection

Enterprise networks generate billions of security events, and an attacker moving from machine to machine
with stolen credentials hides among them. This project combines four log sources from the LANL
*Comprehensive, Multi-Source Cyber-Security Events* dataset (58 days: authentication, processes, network
flows and DNS) into hourly graphs of computers. It learns normal behaviour with a deep model (GNN,
Transformer, 1D-CNN/GRU and GRU encoders, then fusion, a temporal GRU and an edge scorer) and flags
unlikely connections as suspicious. Red-team attack records are used only for evaluation.

CS495 Deep Learning, Fall 2026: Mohamed Aziz Touhami, Ilyes Fatnassi, Tarak Ben Sedrine, Farah Marnissi.

## Status

Data preparation is complete (Deliverable 2, see `notebooks/D2_Dataset_and_Preprocessing.ipynb`); the model phase
is in progress. Best baseline to beat: PR-AUC 0.0018 on test period T1 (edge-hour unit, `notebooks/03_baselines.ipynb`).

## Dataset

The data comes from https://csr.lanl.gov/data/ (A. D. Kent, *Comprehensive, Multi-Source Cyber-Security Events*,
Los Alamos National Laboratory, 2015, DOI 10.17021/1179829). To rebuild everything, put the five raw files
(`auth`, `proc`, `flows`, `dns`, `redteam` `.txt.gz`) in `data/raw/` without extracting them. Teammates who only
train models do not need the raw files: use the prepared Kaggle data package, see [docs/kaggle.md](docs/kaggle.md).

## Setup

Windows (PowerShell); on Windows keep the clone in a short path such as `C:\CS495\`:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    pytest tests/

Linux / macOS:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pytest tests/

Tests that need the prepared `data/` folder skip with a message when it is absent.

## Reproduce the data pipeline

    python scripts/run_pipeline.py                               # steps 2-9, about 71 min on a CPU laptop
    python scripts/run_pipeline.py --debug-days 2 --fresh-debug  # full chain on 2 days into *_debug folders, about 7 min

Each step skips if its output exists (`--force` recomputes, `--from <step>` resumes).

## Pipeline

| Step | What | Main script | Output |
|---|---|---|---|
| 1 | Inspect the raw gzip files | `src/data/inspect_raw.py` | `reports/audit/step1_inspect.txt` |
| 2 | Lossless typed Parquet, one pass, per day | `src/data/to_parquet.py` | `data/parquet/` |
| 3 | Data audit and split candidates | `src/data/audit/run_audit.py` | `reports/audit/`, `configs/splits.yaml` |
| 4 | Cleaning rules and integer ID encoding | `src/data/encode.py` | `data/clean/`, `data/mappings/` |
| 5 | Train-only vocabularies and feature contract | `src/data/fit_vocab.py` | `data/vocab/`, `configs/features.yaml` |
| 6 | Hourly windows and normalisation | `src/data/build_windows.py` | `data/windows/` |
| 7 | Red-team labels (evaluation only) and protocol | `src/eval/build_labels.py` | `data/labels/`, `configs/eval.yaml` |
| 8 | PyTorch Dataset and negative sampling | `src/data/dataset.py` | `TemporalEdgeDataset` |
| 9 | Baselines and evaluation harness | `src/eval/evaluate.py` | `data/scores/`, `reports/results/` |

## Using the prepared data in a model

```python
from src.data.dataset import TemporalEdgeDataset, collate_single

train = TemporalEdgeDataset("train", mode="train", max_target_positives=4096)  # 24 context hours + edges of hour t + negatives
sample = train[0]   # dict: "context" (list of HourData), "target" (src_comp, dst_comp, label), "comp_union", ...
test = TemporalEdgeDataset("test_T1", mode="score")  # mode="score": every edge of hour t, in the order used for evaluation
```

Write one score per edge of `test[i]["target"]` (same order; higher = more suspicious) to
`data/scores/<method>/hour_HHHH.npy` (float32) for every hour 192-887 (validation, test and quiet), then run
`python src/eval/evaluate.py --methods random train_rarity novelty causal_rarity src_fanout <method>`. The results go to
`reports/results/<method>.json` and `reports/results/baselines.csv`. Iterate target hours in chronological order:
consecutive hours share their context through the cache.

## Rules

- Red-team labels are for evaluation only. Code under `src/data`, `src/train` and `src/models` must never read them;
  `tests/test_no_label_leakage.py` enforces this.
- Predict hour t only from earlier hours: a sample never contains features of its target hour.
- Do not change `configs/splits.yaml`, `configs/eval.yaml` or `data/vocab/`: every artifact stores the split hash and
  the loaders refuse a mismatch, and results are only comparable under the same protocol.

## Contributing

Work on a branch `feature/<part>` (for example `feature/gnn-encoder`), open a pull request to `main`, and make sure
`pytest` passes (GitHub Actions runs it on every push and pull request).

## Repository structure

    configs/     split, feature, evaluation and dataset configuration (YAML)
    src/data/    conversion, audit, cleaning, encoding, vocabularies, hourly windows, PyTorch Dataset
    src/eval/    labels (evaluation only), metrics, baselines, evaluation harness
    src/models/  model code (model phase)
    src/train/   training code (model phase)
    src/utils/   configuration and path helpers (LANL_DATA_ROOT, LANL_OUTPUT_ROOT)
    scripts/     pipeline runner and packaging helpers
    tests/       pytest suite
    notebooks/   D2 notebook, 01 audit, 02 preprocessing, 03 baselines (and their builder scripts)
    reports/     small outputs read by the notebooks (csv, json, txt, md, png)
    docs/        Kaggle data package guide
    app/         demo application (later)
    checkpoints/ model checkpoints (not versioned)
    data/        not versioned: built by the pipeline or taken from the Kaggle package
