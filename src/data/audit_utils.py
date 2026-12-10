"""Shared helpers for the Step 3 audit scripts (src/data/audit/*.py).

- scanning a Parquet source (whole, or one day partition at a time)
- user@domain splitting
- exact quantiles from (value, count) frames (so per-day results can be combined)
- json/csv saving, skip-if-exists logic, matplotlib style
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils.config import load_config  # noqa: E402

# Windows consoles default to cp1252; polars tables use box-drawing characters.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

CFG = load_config()
PARQUET_DIR = Path(CFG["paths"]["parquet_dir"])
AUDIT_DIR = Path(CFG["paths"]["audit_dir"])
from src.utils import paths as _P  # noqa: E402
FIG_DIR = _P.FIG_AUDIT
CACHE_DIR = _P.AUDIT_CACHE     # gitignored (under data/)
SPD = CFG["time"]["seconds_per_day"]
SPH = CFG["time"]["seconds_per_hour"]
N_DAYS = CFG["time"]["n_days"]
EVENT_SOURCES = ["auth", "proc", "flows", "dns"]
ALL_SOURCES = EVENT_SOURCES + ["redteam"]
FLOW_DAYS = range(0, 37)   # flows exist on days 0-36 only

for _d in (AUDIT_DIR, FIG_DIR):          # CACHE_DIR (under data/) is created when first written
    _d.mkdir(parents=True, exist_ok=True)

USER_RE = r"^(.*)@([^@]*)$"


# --------------------------------------------------------------------------- scanning
def source_days(source: str) -> list[int]:
    """Day numbers that have a partition for this source."""
    return sorted(int(p.name.split("=")[1]) for p in (PARQUET_DIR / source).glob("day=*"))


def day_file(source: str, day: int) -> Path:
    return PARQUET_DIR / source / f"day={day:02d}" / "part-0000.parquet"


def scan(source: str, days: Iterable[int] | None = None) -> pl.LazyFrame:
    """Lazy scan of a source (optionally restricted to some day partitions). No 'day' column."""
    have = set(source_days(source))
    sel = sorted(have if days is None else have.intersection(days))
    if not sel:
        schema = pl.read_parquet_schema(next((PARQUET_DIR / source).rglob("*.parquet")))
        return pl.LazyFrame(schema=schema)
    return pl.scan_parquet([str(day_file(source, d)) for d in sel])


def iter_days(source: str, days: Iterable[int] | None = None, desc: str = "") -> Iterator[tuple[int, pl.LazyFrame]]:
    """Yield (day, lazyframe) for each existing day partition, with a progress line."""
    have = source_days(source)
    sel = [d for d in have if days is None or d in set(days)]
    dbg = os.environ.get("AUDIT_DEBUG_DAYS") or (str(_P.DEBUG_DAYS) if _P.DEBUG_DAYS else None)  # only the first N days
    if dbg:
        sel = sel[: int(dbg)]
    t0 = time.time()
    for i, d in enumerate(sel):
        yield d, pl.scan_parquet(str(day_file(source, d)))
        if desc:
            print(f"  [{desc}] {source} day {d:02d} ({i + 1}/{len(sel)}) "
                  f"{time.time() - t0:.0f}s", flush=True)


def collect(lf: pl.LazyFrame) -> pl.DataFrame:
    return lf.collect(engine="streaming")


def user_part(col: str) -> pl.Expr:
    return pl.col(col).str.extract(USER_RE, 1)


def domain_part(col: str) -> pl.Expr:
    return pl.col(col).str.extract(USER_RE, 2)


# --------------------------------------------------------------------------- combining
def combine_counts(frames: list[pl.DataFrame], keys: list[str] | str, count_col: str = "n") -> pl.DataFrame:
    """Sum per-day (key..., n) frames into one (key..., n) frame."""
    keys = [keys] if isinstance(keys, str) else keys
    frames = [f for f in frames if f.height]
    if not frames:
        return pl.DataFrame()
    return (pl.concat([f.with_columns(pl.col(count_col).cast(pl.Int64)) for f in frames], how="vertical_relaxed")
            .group_by(keys).agg(pl.col(count_col).sum()).sort(count_col, descending=True))


def quantiles_from_counts(vc: pl.DataFrame, qs: list[float], value: str = "value",
                          count: str = "n") -> dict[str, float]:
    """Exact quantiles (lower/'nearest-rank') from a value-count frame."""
    if vc.height == 0:
        return {f"q{q:g}": None for q in qs}
    s = vc.group_by(value).agg(pl.col(count).sum()).sort(value)
    vals = s[value].to_numpy()
    cum = np.cumsum(s[count].to_numpy())
    total = cum[-1]
    out = {}
    for q in qs:
        k = max(int(np.ceil(q / 100.0 * total)), 1)
        out[f"q{q:g}"] = float(vals[np.searchsorted(cum, k)])
    return out


def dist_summary(vc: pl.DataFrame, value: str = "value", count: str = "n",
                 qs=(50, 90, 95, 99, 99.9), thresholds=(64, 128, 256, 512)) -> dict:
    """Summary of a distribution given as value counts: n, mean, quantiles, max, share > thresholds."""
    s = vc.group_by(value).agg(pl.col(count).sum())
    total = int(s[count].sum())
    vals = s[value].cast(pl.Float64).to_numpy()
    cnt = s[count].to_numpy().astype(np.float64)
    res = {"n": total,
           "mean": float((vals * cnt).sum() / total) if total else None,
           "min": float(vals.min()) if total else None,
           "max": float(vals.max()) if total else None}
    res.update(quantiles_from_counts(s, list(qs), value, count))
    for t in thresholds:
        res[f"share_gt_{t}"] = float(cnt[vals > t].sum() / total) if total else None
    return res


def topk_coverage(counts: pl.DataFrame, ks: Iterable[int], count: str = "n") -> dict[str, float]:
    c = counts.sort(count, descending=True)[count].to_numpy()
    total = c.sum()
    return {f"top_{k}": float(c[:k].sum() / total) for k in ks}


# --------------------------------------------------------------------------- io
def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_csv(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path)


def should_skip(outputs: list[Path], force: bool, name: str) -> bool:
    if not force and all(Path(p).exists() for p in outputs):
        print(f"[{name}] outputs exist -> skipping (use --force to recompute)")
        return True
    return False


def hourly_counts(source: str) -> pl.DataFrame:
    """Step-2 hourly counts (hour, day, events) for a source."""
    return pl.read_csv(AUDIT_DIR / f"hourly_counts_{source}.csv")


# --------------------------------------------------------------------------- plotting
def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    return plt


def savefig(fig, name: str) -> Path:
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


class Timer:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        print(f"[{self.name}] {time.time() - self.t0:.1f}s", flush=True)
