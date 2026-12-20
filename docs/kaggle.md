# Training on Kaggle with the prepared data package

The prepared hourly windows (about 1.3 GB) are shared as a **private Kaggle dataset**, so model training can run on
a Kaggle GPU without the 12 GB of raw logs. The code always comes from this repository.

## What the data package contains

| path in the package | content |
|---|---|
| `data/windows/` | `hours/hour_HHHH.npz` (hours 0-887), `index.parquet`, `host_hour_index.parquet`, `edge_first_seen.parquet` |
| `data/vocab/` | train-only vocabularies, port buckets, normalisation statistics |
| `data/mappings/` | integer ID tables (computers, users, processes, ports, enums) |
| `data/labels/` | red-team ground truth, **evaluation only** |
| `configs/` | the configuration files the data was built with |
| `manifest.json`, `verify_package.py` | sha256 of every file and a verification script |

## 1. Get access to the dataset

The dataset owner shares the private dataset with your Kaggle account (Kaggle: dataset page, *Settings*, *Sharing*).
Once shared, it appears under *Your Work*, *Datasets*, *Shared with you*. Accept the LANL data terms: keep it private
and cite Kent (2015), DOI 10.17021/1179829.

## 2. Create a Kaggle notebook with a GPU

New notebook, then in the right-hand panel: *Session options*, *Accelerator*: GPU; *Internet*: on (needed to
clone the repository); *Add input*: the shared dataset. Kaggle mounts it read-only under
`/kaggle/input/<dataset-name>/`. Check the exact folder name in the *Input* panel; if Kaggle kept the zip as
a folder, the data is one level deeper (for example `/kaggle/input/<dataset-name>/lanl-anomaly-data/data`).

## 3. Clone the repository and install what Kaggle lacks

The repository is private: clone it with a GitHub personal access token stored as a Kaggle secret
(*Add-ons*, *Secrets*, for example under the name `GITHUB_TOKEN`), never written in the notebook.

```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
repo = "github.com/<owner>/LANL-Multi-Source-Anomaly-Detection.git"   # the repository you were invited to
!git clone https://{token}@{repo} /kaggle/working/lanl
%cd /kaggle/working/lanl
!pip install -q polars torch_geometric        # torch, numpy, pandas, pyarrow and matplotlib are preinstalled
```

## 4. Point the code at the data

```python
import os
os.environ["LANL_DATA_ROOT"] = "/kaggle/input/<dataset-name>/data"   # read-only prepared data
os.environ["LANL_OUTPUT_ROOT"] = "/kaggle/working/data"               # scores and other written data outputs
```

`src/utils/paths.py` reads both variables: every `data/*` folder that is read comes from `LANL_DATA_ROOT`, and data
written by the code (for example `data/scores/<method>/`) goes to `LANL_OUTPUT_ROOT`. Reports and checkpoints are
written inside the clone (`/kaggle/working/lanl/reports`, `/kaggle/working/lanl/checkpoints`). Configs are read from
the repository; their split hash must match the data, otherwise the loaders stop with a clear error.

## 5. Check the data and the loading layer (3 hours)

```python
!python src/data/check_dataset.py --quick 3
```

This checks host re-indexing, tensor shapes, finite values and the score-mode edge order on 3 test hours, then runs a
small untrained forward and backward pass on the GPU and prints the GPU memory used. It takes about a minute and
writes `reports/prep/check_dataset_quick.txt`. Optionally, verify every file hash first:

```python
!python /kaggle/input/<dataset-name>/verify_package.py --package /kaggle/input/<dataset-name> --repo .
```

## 6. Train, score and evaluate the model

Training reads `configs/model.yaml` (sizes) and `configs/train.yaml` (epochs, learning rate, ...). On Kaggle, set
`num_workers: 2` in `configs/train.yaml` to load the next hour while the GPU works.

```python
!python src/train/train.py --epochs 1 --max-train-hours 3 --max-val-hours 2   # smoke run first (a few minutes)
!python src/train/train.py                                                    # full training
!python src/train/score.py                                                    # scores for hours 192-887
!python src/eval/baselines.py                                                 # baseline scores (not in the package)
!python src/eval/evaluate.py --methods random train_rarity novelty causal_rarity src_fanout multi_source
```

Checkpoints, `history.json` and logs go to `checkpoints/multi_source/`; scores to `$LANL_OUTPUT_ROOT/scores/multi_source/`.
If the session stops, `python src/train/train.py --resume` continues from `last.pt`. The package has no score files, so
run `python src/eval/baselines.py` once before `evaluate.py` (it writes the five baseline scores).

## 7. Experiments: fusion strategies and source ablations

`scripts/run_experiments.sh` trains, scores and evaluates named runs; each run is the default configuration plus
`--set` overrides, with its own `checkpoints/<name>/` and `scores/<name>/` folder.

| group | runs | question |
|---|---|---|
| `main` | `multi_source` | the complete model (concat fusion, four sources) |
| `fusion` | `fusion_mean`, `fusion_attention` | does the fusion strategy matter? |
| `single` | `only_auth`, `only_proc`, `only_flows`, `only_dns` | how good is each encoder alone? |
| `loo` | `no_auth`, `no_proc`, `no_flows`, `no_dns` | what does each source add to the full model? |

```python
!bash scripts/run_experiments.sh main            # first: the full model
!EPOCHS=5 bash scripts/run_experiments.sh fusion single loo
```

Already scored runs are skipped and interrupted ones resume from `last.pt`, so the command can simply be repeated in
a new session (after restoring `checkpoints/` and the score folders, see the notes). At the end it runs `evaluate.py`
and `src/eval/compare.py`, which writes `reports/results/comparison.md` (T1/T2 PR-AUC, ROC-AUC, Precision@K, gain over
the best baseline `causal_rarity`, T1 PR-AUC 0.0018) and the same table excluding source host C17693.
Hyperparameters can be tuned the same way, e.g.
`python src/train/train.py --method-name lr5e-4 --set learning_rate=0.0005`; select on `val_ap` in `history.json`,
never on the test metrics.

## Notes

- Use the setup in `README.md` ("Using the prepared data in a model") to build `TemporalEdgeDataset` samples.
- Labels under `data/labels/` are for evaluation only; training code must never read them.
- `/kaggle/working/` is kept only with the notebook version: download checkpoints and scores, or save them as a new
  dataset version.
- The dataset owner rebuilds the package with `python scripts/make_kaggle_package.py` (after the full pipeline).
