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

## Notes

- Use the setup in `README.md` ("Using the prepared data in a model") to build `TemporalEdgeDataset` samples.
- Labels under `data/labels/` are for evaluation only; training code must never read them.
- `/kaggle/working/` is kept only with the notebook version: download checkpoints and scores, or save them as a new
  dataset version.
- The dataset owner rebuilds the package with `python scripts/make_kaggle_package.py` (after the full pipeline).
