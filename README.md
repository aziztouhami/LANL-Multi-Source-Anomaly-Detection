# LANL Multi-Source Anomaly Detection

Enterprise networks generate billions of security events, and an attacker moving from machine to machine
with stolen credentials hides among them. This project combines four log sources from the LANL
*Comprehensive, Multi-Source Cyber-Security Events* dataset (58 days: authentication, processes, network
flows and DNS) into hourly graphs of computers. It learns normal behaviour with a deep model (GNN,
Transformer, 1D-CNN/GRU and GRU encoders, then fusion, a temporal GRU and an edge scorer) and flags
unlikely connections as suspicious. Red-team attack records are used only for evaluation.

CS495 Deep Learning, Fall 2026: Mohamed Aziz Touhami, Ilyes Fatnassi, Tarak Ben Sedrine, Farah Marnissi.

## Status

Data preparation is complete (Deliverable 2, see `notebooks/D2_Dataset_and_Preprocessing.ipynb`). The model
(`src/models/`) has been trained for 10 epochs and evaluated. It does **not** beat the best baseline: PR-AUC on test period
T1 is 0.0004, against 0.0018 for `causal_rarity` (edge-hour unit). Results and analysis are in
[docs/report.md](docs/report.md), including the source and fusion experiments. An extension that
gives the scorer the history of each pair (`pair_history`) matches the baseline on T1 (0.0019) and exceeds it on T2; it was
chosen after seeing the test results, so it needs confirmation.
A line-by-line guide to the model and training code is in [docs/model.md](docs/model.md).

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

## Train, score and evaluate the model

    python src/train/train.py --epochs 1 --max-train-hours 3 --max-val-hours 2   # smoke run
    python src/train/train.py      # self-supervised training -> checkpoints/multi_source/best.pt
    python src/train/score.py      # anomaly scores (-logit) for hours 192-887 -> data/scores/multi_source/
    python src/eval/evaluate.py --methods random train_rarity novelty causal_rarity src_fanout multi_source

Model sizes are in `configs/model.yaml`, training settings in `configs/train.yaml`. The model learns which edges
normally exist (real edges of hour t vs sampled non-edges) and is selected on the same task over the validation
hours; red-team labels are only read by `evaluate.py`. On Kaggle see [docs/kaggle.md](docs/kaggle.md), section 6.

## Demo application

    streamlit run app/streamlit_app.py

Shows the results of every method, the most suspicious connections of a test period and the activity of one computer.
The tabs *Results*, *Experiments* and *Missed attacks* work straight after cloning, without the dataset:

    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install streamlit altair polars numpy pyyaml matplotlib
    streamlit run app/streamlit_app.py

*Suspicious connections* and *Explore a computer* also need `data/` and score files (the steps above). Known red-team
activity is marked on screen for checking only.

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

    configs/     split, feature, evaluation, dataset, model and training configuration (YAML)
    src/data/    conversion, audit, cleaning, encoding, vocabularies, hourly windows, PyTorch Dataset
    src/eval/    labels (evaluation only), metrics, baselines, evaluation harness
    src/models/  the four encoders, fusion, temporal GRU, edge scorer and the full MultiSourceModel
    src/train/   training loop, scoring script, validation metrics, checkpoint helpers
    app/         Streamlit demo application
    src/utils/   configuration and path helpers (LANL_DATA_ROOT, LANL_OUTPUT_ROOT)
    scripts/     pipeline runner and packaging helpers
    tests/       pytest suite
    notebooks/   D2 notebook, 01 audit, 02 preprocessing, 03 baselines (and their builder scripts)
    reports/     small outputs read by the notebooks (csv, json, txt, md, png)
    docs/        model and training guide (model.md), Kaggle data package guide (kaggle.md)
    checkpoints/ model checkpoints, created by training (not versioned)
    data/        not versioned: built by the pipeline or taken from the Kaggle package
