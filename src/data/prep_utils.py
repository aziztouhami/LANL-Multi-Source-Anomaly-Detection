"""Shared helpers for Step 4 (cleaning + encoding): paths, day iteration, logging, json.

PREP_DEBUG_DAYS=N  -> smoke-test mode: only the first N day partitions of every source are used, and all
outputs go to *_debug folders (data/mappings_debug, data/clean_debug, reports/prep_debug), so a smoke
test never pollutes the real outputs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Iterator

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils.config import load_config  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

CFG = load_config()
from src.utils import paths as P  # noqa: E402

PREP = yaml.safe_load(P.config("prep.yaml").read_text(encoding="utf-8"))
# PREP_DEBUG_DAYS (legacy smoke test): first N days, writes *_debug, READS the real upstream artifacts.
# LANL_DEBUG_DAYS (end-to-end debug chain): first N days, reads AND writes *_debug everywhere (src/utils/paths.py).
_LEGACY = int(os.environ.get("PREP_DEBUG_DAYS", "0") or 0)
DEBUG_DAYS = P.DEBUG_DAYS or _LEGACY
_SUFFIX = "_debug" if DEBUG_DAYS else ""

PARQUET_DIR = Path(CFG["paths"]["parquet_dir"])
CLEAN_DIR = ROOT / (PREP["paths"]["clean_dir"] + _SUFFIX)
MAP_DIR = ROOT / (PREP["paths"]["mappings_dir"] + _SUFFIX)
REPORT_DIR = ROOT / (PREP["paths"]["prep_report_dir"] + _SUFFIX)
SOURCES = ["redteam", "dns", "flows", "proc", "auth"]   # small first
GB = 1024 ** 3
for _d in (CLEAN_DIR, MAP_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def raw_days(source: str) -> list[int]:
    days = sorted(int(p.name.split("=")[1]) for p in (PARQUET_DIR / source).glob("day=*"))
    return days[:DEBUG_DAYS] if DEBUG_DAYS else days


def raw_file(source: str, day: int) -> Path:
    return PARQUET_DIR / source / f"day={day:02d}" / "part-0000.parquet"


def clean_file(source: str, day: int, root: Path | None = None) -> Path:
    return (root or CLEAN_DIR) / source / f"day={day:02d}" / "part.parquet"


def iter_raw(source: str, log: logging.Logger | None = None) -> Iterator[tuple[int, pl.LazyFrame]]:
    days = raw_days(source)
    t0 = time.time()
    for i, d in enumerate(days):
        yield d, pl.scan_parquet(str(raw_file(source, d)))
        if log and (i + 1) % 10 == 0:
            log.info(f"{source}: {i + 1}/{len(days)} days, {time.time() - t0:.0f}s")


def make_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(REPORT_DIR / f"{name}.log", mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    if DEBUG_DAYS:
        logger.info(f"*** SMOKE-TEST MODE: PREP_DEBUG_DAYS={DEBUG_DAYS}, outputs in *_debug folders ***")
    return logger


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                    encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def frame_hash(df: pl.DataFrame) -> str:
    """Content hash of a table (order-sensitive, dtype-independent)."""
    return hashlib.sha256(df.write_csv().encode("utf-8")).hexdigest()


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


# --------------------------------------------------------------------------- Step 5: train-only fitting
# Step 5 always READS the real data/clean (debug mode only limits the days) and WRITES to *_debug folders.
CLEAN_READ_DIR = P.CLEAN                 # legacy smoke test reads the real data; LANL debug reads the debug twin
MAP_READ_DIR = P.MAPPINGS
VOCAB_READ_DIR = P.VOCAB
VOCAB_DIR = ROOT / ("data/vocab" + _SUFFIX)
VOCAB_DIR.mkdir(parents=True, exist_ok=True)
WINDOWS_DIR = P.WINDOWS
SPLITS_PATH = P.config("splits.yaml")
SPLITS = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))
TRAIN_START, TRAIN_END = SPLITS["parts"]["train"]["start_hour"], SPLITS["parts"]["train"]["end_hour"]


class LeakageError(RuntimeError):
    """Raised when a fitting function receives rows outside the train split."""


def split_hash() -> str:
    """sha256 of configs/splits.yaml; stored in every fitted artifact, checked by step 6.

    Hashed with CRLF line endings whatever the checkout uses: the data package was built on Windows (CRLF), while git
    checks the file out with LF on macOS, Linux and Kaggle. Any change to the content still changes the hash.
    """
    text = SPLITS_PATH.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text.replace(b"\n", b"\r\n")).hexdigest()


def check_split_hash(meta: dict, what: str = "artifact") -> None:
    """Refuse to continue if an artifact was fitted under a different split config."""
    h = split_hash()
    if meta.get("split_hash") != h:
        raise LeakageError(f"{what} was fitted with split hash {meta.get('split_hash')!r}, current configs/splits.yaml "
                           f"hash is {h!r}. Re-run step 5 (fit_vocab.py --force).")


def assert_train(df: pl.DataFrame, hour_col: str = "hour") -> pl.DataFrame:
    """Every fitting function calls this FIRST: all rows must lie in train hours [TRAIN_START, TRAIN_END)."""
    if hour_col not in df.columns:
        raise LeakageError(f"input has no '{hour_col}' column, cannot prove it is train-only")
    if df.height:
        lo, hi = df[hour_col].min(), df[hour_col].max()
        if lo < TRAIN_START or hi >= TRAIN_END:
            raise LeakageError(f"non-train rows in fitting input: hour range [{lo}, {hi}] "
                               f"outside train [{TRAIN_START}, {TRAIN_END})")
    return df


def train_days() -> list[int]:
    days = list(range(TRAIN_START // 24, (TRAIN_END - 1) // 24 + 1))
    return days[:DEBUG_DAYS] if DEBUG_DAYS else days


def clean_day(source: str, day: int) -> Path:
    return CLEAN_READ_DIR / source / f"day={day:02d}" / "part.parquet"


def read_train_day(source: str, day: int, columns: list[str]) -> pl.DataFrame:
    """Rows of one clean day restricted to train hours (the hour column is always included)."""
    cols = list(dict.fromkeys(["hour"] + columns))
    p = clean_day(source, day)
    if not p.exists():
        return pl.DataFrame(schema={c: pl.Int32 for c in cols})
    return (pl.scan_parquet(str(p)).select(cols)
            .filter((pl.col("hour") >= TRAIN_START) & (pl.col("hour") < TRAIN_END)).collect())
