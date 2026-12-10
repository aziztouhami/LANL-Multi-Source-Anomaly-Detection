"""Step 2: one-pass, lossless conversion of the raw LANL .gz files to day-partitioned Parquet.

Reads each raw file exactly once (streaming, never decompressed to disk), writes
    <out-dir>/<source>/day=DD/part-0000.parquet      (hive style, day = time // 86400)
and collects cheap statistics in the same pass (row counts, malformed lines, time range,
sortedness, null counts, hourly event counts).

Only transformation: "?" -> null. No splitting, mapping, dropping or deduplication.

Resumable: a source with <out-dir>/<source>/_SUCCESS.json is skipped unless --force.
Crash-safe: output is written to <source>.tmp/ and renamed only after success.

Usage:
    python src/data/to_parquet.py --max-rows 2000000          # test mode -> data/parquet_test/
    python src/data/to_parquet.py --sources redteam dns flows proc
    python src/data/to_parquet.py --sources auth
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config  # noqa: E402

GB = 1024 ** 3
LOG_EVERY_BATCHES = 50
MAX_MALFORMED_SAVED = 100


# --------------------------------------------------------------------------- helpers
def keep_awake(on: bool) -> None:
    """Prevent Windows from sleeping while a conversion runs (no-op elsewhere)."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:  # pragma: no cover
        pass


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def make_logger(source: str, audit_dir: Path) -> logging.Logger:
    logger = logging.getLogger(f"to_parquet.{source}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(audit_dir / f"to_parquet_{source}.log", mode="w", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    for h in (fh, sh):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


class MalformedCollector:
    """invalid_row_handler for pyarrow.csv: counts and skips rows with the wrong column count."""

    def __init__(self) -> None:
        self.count = 0
        self.samples: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, row) -> str:
        with self._lock:
            self.count += 1
            if len(self.samples) < MAX_MALFORMED_SAVED:
                where = f"line {row.number} " if row.number is not None else ""
                self.samples.append(
                    f"{where}expected={row.expected_columns} "
                    f"actual={row.actual_columns}: {row.text}")
        return "skip"


class DayWriters:
    """One ParquetWriter per day; buffers batches and flushes full row groups."""

    def __init__(self, root: Path, schema: pa.Schema, compression: str, row_group_size: int):
        self.root = root
        self.schema = schema
        self.compression = compression
        self.rgs = row_group_size
        self.writers: dict[int, pq.ParquetWriter] = {}
        self.buffers: dict[int, list[pa.RecordBatch]] = {}
        self.buffered: dict[int, int] = {}
        self.rows_written = 0

    def _writer(self, day: int) -> pq.ParquetWriter:
        w = self.writers.get(day)
        if w is None:
            d = self.root / f"day={day:02d}"
            d.mkdir(parents=True, exist_ok=True)
            w = pq.ParquetWriter(d / "part-0000.parquet", self.schema,
                                 compression=self.compression)
            self.writers[day] = w
        return w

    def add(self, day: int, batch: pa.RecordBatch) -> None:
        self.buffers.setdefault(day, []).append(batch)
        self.buffered[day] = self.buffered.get(day, 0) + batch.num_rows
        while self.buffered[day] >= self.rgs:
            table = pa.Table.from_batches(self.buffers[day], schema=self.schema)
            head, tail = table.slice(0, self.rgs), table.slice(self.rgs)
            self._writer(day).write_table(head, row_group_size=self.rgs)
            self.rows_written += head.num_rows
            self.buffers[day] = tail.to_batches()
            self.buffered[day] = tail.num_rows

    def flush(self, day: int) -> None:
        if self.buffered.get(day, 0) > 0:
            table = pa.Table.from_batches(self.buffers[day], schema=self.schema)
            self._writer(day).write_table(table, row_group_size=self.rgs)
            self.rows_written += table.num_rows
        self.buffers[day] = []
        self.buffered[day] = 0

    def flush_days_before(self, day: int) -> None:
        """When data is time-sorted, earlier days are complete: free their buffers."""
        for d in [d for d, n in self.buffered.items() if n > 0 and d < day]:
            self.flush(d)

    def close(self) -> None:
        for d in list(self.buffered):
            self.flush(d)
        for w in self.writers.values():
            w.close()
        self.writers.clear()


# --------------------------------------------------------------------------- core
def convert_source(source: str, cfg: dict, out_dir: Path, max_rows: int, block_mb: int,
                   force: bool, max_day: int = 0) -> dict | None:
    scfg = cfg["sources"][source]
    raw_path = Path(cfg["paths"]["raw_dir"]) / scfg["file"]
    audit_dir = Path(cfg["paths"]["audit_dir"])
    audit_dir.mkdir(parents=True, exist_ok=True)
    spd, sph = cfg["time"]["seconds_per_day"], cfg["time"]["seconds_per_hour"]

    final_dir = out_dir / source
    tmp_dir = out_dir / f"{source}.tmp"
    success_file = final_dir / "_SUCCESS.json"

    if success_file.exists() and not force:
        print(f"[{source}] already done ({success_file}) -- skipping (use --force to redo)")
        return json.loads(success_file.read_text(encoding="utf-8"))

    test_mode = max_rows > 0
    log_name = f"{source}_test" if test_mode else source
    log = make_logger(log_name, audit_dir)
    log.info(f"source={source} raw={raw_path} out={final_dir} max_rows={max_rows or 'ALL'} "
             f"block_mb={block_mb}")

    if tmp_dir.exists():
        log.info(f"removing stale temp dir {tmp_dir}")
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    columns = scfg["columns"]
    int_cols = set(scfg.get("int_columns", []))
    types = {c: (pa.int64() if c in int_cols else pa.string()) for c in columns}
    schema = pa.schema([(c, types[c]) for c in columns])

    malformed = MalformedCollector()
    read_opts = pacsv.ReadOptions(column_names=columns, block_size=block_mb * 1024 * 1024,
                                  use_threads=True)
    parse_opts = pacsv.ParseOptions(delimiter=",", quote_char=False, double_quote=False,
                                    escape_char=False, newlines_in_values=False,
                                    invalid_row_handler=malformed)
    conv_opts = pacsv.ConvertOptions(column_types=types, null_values=["?"],
                                     strings_can_be_null=True, quoted_strings_can_be_null=True,
                                     check_utf8=True)

    pq_cfg = cfg["parquet"]
    writers = DayWriters(tmp_dir, schema, pq_cfg["compression"], int(pq_cfg["row_group_size"]))

    rows_valid = 0
    null_counts = {c: 0 for c in columns}
    hourly = np.zeros(cfg["time"]["n_days"] * 24, dtype=np.int64)
    time_min, time_max = None, None
    prev_batch_max = None
    ooo_batches = 0           # batches starting before previous batch's max time
    unsorted_within = 0       # batches that are not internally sorted
    n_batches = 0
    t0 = time.time()

    keep_awake(True)
    try:
        with pa.input_stream(str(raw_path), compression="gzip") as stream:
            reader = pacsv.open_csv(stream, read_options=read_opts, parse_options=parse_opts,
                                    convert_options=conv_opts)
            for batch in reader:
                if batch.num_rows == 0:
                    continue
                if test_mode and rows_valid + batch.num_rows > max_rows:
                    batch = batch.slice(0, max_rows - rows_valid)
                stop_day = False
                if max_day:                                  # files are time-sorted: stop at the first row of day max_day
                    tcol = batch.column(0).to_numpy(zero_copy_only=False)
                    cut = int(np.searchsorted(tcol, max_day * spd, side="left"))
                    if cut < batch.num_rows:
                        batch, stop_day = batch.slice(0, cut), True
                    if batch.num_rows == 0:
                        break
                n_batches += 1
                rows_valid += batch.num_rows

                t = batch.column(0).to_numpy(zero_copy_only=False)
                if batch.column(0).null_count:  # should never happen (time is never "?")
                    raise ValueError(f"null time values in batch {n_batches}")
                bmin, bmax = int(t.min()), int(t.max())
                time_min = bmin if time_min is None else min(time_min, bmin)
                time_max = bmax if time_max is None else max(time_max, bmax)
                if prev_batch_max is not None and bmin < prev_batch_max:
                    ooo_batches += 1
                if t.size > 1 and np.any(t[1:] < t[:-1]):
                    unsorted_within += 1
                prev_batch_max = bmax if prev_batch_max is None else max(prev_batch_max, bmax)

                for i, c in enumerate(columns):
                    null_counts[c] += batch.column(i).null_count

                hours = t // sph
                if hours.max() >= hourly.size:
                    hourly = np.pad(hourly, (0, int(hours.max()) + 1 - hourly.size))
                hourly += np.bincount(hours, minlength=hourly.size)

                days = t // spd
                dmin, dmax = int(days.min()), int(days.max())
                if dmin == dmax:
                    writers.add(dmin, batch)
                else:
                    for d in np.unique(days):
                        mask = pa.array(days == d)
                        writers.add(int(d), batch.filter(mask))
                if unsorted_within == 0 and ooo_batches == 0:
                    writers.flush_days_before(dmin)

                if n_batches % LOG_EVERY_BATCHES == 0:
                    el = time.time() - t0
                    log.info(f"batches={n_batches:,} rows={rows_valid:,} "
                             f"({rows_valid / el:,.0f} rows/s) day={dmax} "
                             f"malformed={malformed.count:,} elapsed={el / 60:.1f} min")
                if (test_mode and rows_valid >= max_rows) or stop_day:
                    break
        writers.close()
    except BaseException:
        keep_awake(False)
        try:
            writers.close()
        except Exception:
            pass
        log.exception("conversion FAILED -- temp dir left at %s, final dir untouched", tmp_dir)
        raise
    keep_awake(False)

    elapsed = time.time() - t0
    rows_written = writers.rows_written
    rows_read = rows_valid + malformed.count
    if rows_written != rows_valid:
        raise RuntimeError(f"[{source}] rows_written={rows_written} != valid rows={rows_valid}")

    # hourly counts csv
    last_hour = int(time_max // sph) if time_max is not None else -1
    hourly = hourly[: last_hour + 1]
    suffix = "_test" if test_mode else ""
    hourly_path = audit_dir / f"hourly_counts_{source}{suffix}.csv"
    with open(hourly_path, "w", encoding="utf-8", newline="") as f:
        f.write("hour,day,events\n")
        for h, n in enumerate(hourly):
            f.write(f"{h},{h // 24},{int(n)}\n")

    mal_path = audit_dir / f"malformed_{source}{suffix}.txt"
    mal_path.write_text(f"malformed_lines={malformed.count}\n" + "\n".join(malformed.samples)
                        + "\n", encoding="utf-8")

    size_bytes = dir_size(tmp_dir)
    stats = {
        "source": source,
        "raw_file": str(raw_path),
        "test_mode": test_mode,
        "max_rows": max_rows,
        "max_day": max_day,
        "rows_read": rows_read,
        "rows_written": rows_written,
        "malformed_lines": malformed.count,
        "time_min": time_min,
        "time_max": time_max,
        "day_min": None if time_min is None else time_min // spd,
        "day_max": None if time_max is None else time_max // spd,
        "is_sorted": ooo_batches == 0 and unsorted_within == 0,
        "out_of_order_batches": ooo_batches,
        "batches_unsorted_within": unsorted_within,
        "n_batches": n_batches,
        "null_counts": null_counts,
        "null_pct": {c: (100.0 * n / rows_written if rows_written else 0.0)
                     for c, n in null_counts.items()},
        "schema": {c: str(types[c]) for c in columns},
        "elapsed_sec": round(elapsed, 1),
        "rows_per_sec": round(rows_valid / elapsed) if elapsed > 0 else None,
        "parquet_size_gb": round(size_bytes / GB, 4),
        "n_day_partitions": len(list(tmp_dir.glob("day=*"))),
        "compression": pq_cfg["compression"],
        "row_group_size": int(pq_cfg["row_group_size"]),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (tmp_dir / "_SUCCESS.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if final_dir.exists():
        shutil.rmtree(final_dir)
    tmp_dir.rename(final_dir)

    log.info(f"DONE rows_read={rows_read:,} rows_written={rows_written:,} "
             f"malformed={malformed.count:,} days={stats['day_min']}-{stats['day_max']} "
             f"sorted={stats['is_sorted']} size={stats['parquet_size_gb']:.3f} GB "
             f"elapsed={elapsed / 60:.1f} min ({stats['rows_per_sec']:,} rows/s)")
    log.info(f"null counts: {null_counts}")
    return stats


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Convert raw LANL .gz files to day-partitioned Parquet.")
    ap.add_argument("--sources", nargs="+", default=["redteam", "dns", "flows", "proc", "auth"],
                    choices=list(cfg["sources"]))
    ap.add_argument("--max-rows", type=int, default=0, help="0 = full file; >0 = test mode")
    ap.add_argument("--max-day", type=int, default=0, help="debug: keep only days < MAX_DAY (default from LANL_DEBUG_DAYS)")
    ap.add_argument("--out-dir", default=None,
                    help="default: config parquet_dir (or data/parquet_test in test mode)")
    ap.add_argument("--block-mb", type=int, default=64)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.max_rows > 0:
        out_dir = Path(cfg["project_root"]) / "data" / "parquet_test"
    else:
        out_dir = Path(cfg["paths"]["parquet_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for src in args.sources:
        try:
            convert_source(src, cfg, out_dir, args.max_rows, args.block_mb, args.force,
                           args.max_day or cfg.get("debug_days", 0))
        except Exception as e:
            print(f"[{src}] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(src)
    if failed:
        print(f"Failed sources: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
