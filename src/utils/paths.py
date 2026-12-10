"""Central path registry for the whole pipeline.

LANL_DEBUG_DAYS=N (environment) switches EVERY output and every generated config to a *_debug twin
(configs_debug/, data/parquet_debug/, data/clean_debug/, ..., reports/audit_debug/, ...) and limits processing to
the first N days, so the full chain can be run end to end without touching the real outputs. Only data/raw is shared
(read-only). Static configs (data.yaml, prep.yaml) are copied into configs_debug/ on first use.

LANL_DATA_ROOT=/path/to/data points every data/* folder that is READ somewhere else (e.g. a read-only Kaggle input
dataset); LANL_OUTPUT_ROOT=/path redirects written data outputs (scores) to a writable place (e.g. /kaggle/working/data).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEBUG_DAYS = int(os.environ.get("LANL_DEBUG_DAYS", "0") or 0)
S = "_debug" if DEBUG_DAYS else ""

CONFIGS = ROOT / f"configs{S}"
STATIC_CONFIGS = ("data.yaml", "prep.yaml")
DATA = Path(os.environ["LANL_DATA_ROOT"]) if os.environ.get("LANL_DATA_ROOT") else ROOT / "data"   # e.g. /kaggle/input/...
RAW = DATA / "raw"
PARQUET = DATA / f"parquet{S}"
CLEAN = DATA / f"clean{S}"
MAPPINGS = DATA / f"mappings{S}"
VOCAB = DATA / f"vocab{S}"
WINDOWS = DATA / f"windows{S}"
LABELS = DATA / f"labels{S}"
# Written outputs go to LANL_OUTPUT_ROOT when set (e.g. /kaggle/working/data), else to the repository's data/ folder,
# so a read-only LANL_DATA_ROOT (Kaggle input) is never written to.
OUTPUT_DATA = Path(os.environ["LANL_OUTPUT_ROOT"]) if os.environ.get("LANL_OUTPUT_ROOT") else ROOT / "data"
SCORES = OUTPUT_DATA / f"scores{S}"
CHECKPOINTS = ROOT / "checkpoints"
AUDIT_CACHE = DATA / f"audit_cache{S}"
REPORTS = ROOT / "reports"
AUDIT_REPORTS = REPORTS / f"audit{S}"
PREP_REPORTS = REPORTS / f"prep{S}"
RESULTS = REPORTS / f"results{S}"
FIG_AUDIT = REPORTS / "figures" / f"audit{S}"
FIG_PREP = REPORTS / "figures" / f"prep{S}"
FIG_RESULTS = REPORTS / "figures" / f"results{S}"

if DEBUG_DAYS:
    CONFIGS.mkdir(exist_ok=True)
    for _n in STATIC_CONFIGS:
        if not (CONFIGS / _n).exists():
            shutil.copy(ROOT / "configs" / _n, CONFIGS / _n)


def config(name: str) -> Path:
    return CONFIGS / name


def rel(p) -> str:
    """Path relative to the project root (forward slashes) -- used in every report so no absolute path is written."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.name
