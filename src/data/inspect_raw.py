"""Step 1: quick inspection of the raw LANL multi-source files.

Reads only the first N lines of each compressed file (never extracts, never
loads a whole file). Supports both .zip archives (via zipfile) and .gz files
(via gzip), since the LANL files are distributed as gzip (*.txt.gz).

Usage:
    python src/data/inspect_raw.py [--data-dir data/raw] [--n-lines 10]
                                   [--out reports/audit/step1_inspect.txt]
"""
from __future__ import annotations

import argparse
import gzip
import io
import shutil
import struct
import sys
import zipfile
from pathlib import Path

GB = 1024 ** 3

EXPECTED = {
    "auth": ["time", "src_user@domain", "dst_user@domain", "src_computer",
             "dst_computer", "auth_type", "logon_type", "auth_orientation",
             "success_or_failure"],
    "proc": ["time", "user@domain", "computer", "process_name", "start_or_end"],
    "flows": ["time", "duration", "src_computer", "src_port", "dst_computer",
              "dst_port", "protocol", "packet_count", "byte_count"],
    "dns": ["time", "src_computer", "resolved_computer"],
    "redteam": ["time", "user@domain", "src_computer", "dst_computer"],
}
# Order matters: check "redteam" before shorter names that could be substrings.
SOURCE_ORDER = ["redteam", "flows", "auth", "proc", "dns"]

COMPRESS_NOTE = {0: "stored", 8: "deflate", 12: "bzip2", 14: "lzma"}

# For gzip, bytes of decompressed data used to estimate the compression ratio.
GZ_SAMPLE_BYTES = 64 * 1024 * 1024


class Tee:
    """Collects output lines; prints and stores them."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        self.lines.append(msg)


def detect_source(*names: str) -> str | None:
    joined = " ".join(names).lower()
    for src in SOURCE_ORDER:
        if src in joined:
            return src
    return None


def is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except ValueError:
        return False


def read_head(binary_stream, n_lines: int) -> list[str]:
    text = io.TextIOWrapper(binary_stream, encoding="utf-8", errors="replace", newline="")
    lines = []
    for i, line in enumerate(text):
        if i >= n_lines:
            break
        lines.append(line.rstrip("\r\n"))
    return lines


def report_sample(out: Tee, source: str | None, lines: list[str]) -> None:
    out(f"    first {len(lines)} lines:")
    for ln in lines:
        out(f"      | {ln}")
    if not lines:
        out("    (file is empty)")
        return

    col_counts = sorted({len(ln.split(",")) for ln in lines})
    first_field = lines[0].split(",")[0]
    header = not is_int(first_field)
    has_q = any("?" in ln.split(",") for ln in lines)
    has_q_any = any("?" in ln for ln in lines)

    out(f"    column counts seen     : {col_counts}")
    out(f"    first line is header?  : {'YES' if header else 'no'} (first field = {first_field!r})")
    out(f"    '?' field present      : {'YES' if has_q else 'no'}"
        + ("" if has_q or not has_q_any else "  ('?' appears inside a field, not as a whole field)"))

    if source is None:
        out("    expected columns       : UNKNOWN source (name has no auth/proc/flows/dns/redteam)")
        return
    exp = EXPECTED[source]
    status = "OK" if col_counts == [len(exp)] else "MISMATCH"
    out(f"    source                 : {source}")
    out(f"    expected columns       : {len(exp)} -> {', '.join(exp)}")
    out(f"    column check           : {status}")


def inspect_zip(out: Tee, path: Path, n_lines: int) -> int:
    total_uncompressed = 0
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            ct = info.compress_type
            out(f"  member: {info.filename}")
            out(f"    compressed size        : {info.compress_size / GB:.3f} GB")
            out(f"    uncompressed size      : {info.file_size / GB:.3f} GB")
            out(f"    compression method     : {ct} ({COMPRESS_NOTE.get(ct, 'other')}; "
                f"8=deflate, 12=bzip2, 14=lzma)")
            total_uncompressed += info.file_size
            with zf.open(info) as fh:
                lines = read_head(fh, n_lines)
            report_sample(out, detect_source(path.name, info.filename), lines)
    return total_uncompressed


def gzip_uncompressed_estimate(path: Path) -> tuple[int, int, str]:
    """Return (estimated_size, isize_trailer, method_note) for a gzip file.

    The gzip trailer stores the uncompressed size modulo 2**32, which is useless
    alone for multi-GB files. We estimate the compression ratio from the first
    GZ_SAMPLE_BYTES of decompressed data, then pick the size congruent to the
    trailer value (mod 2**32) that is closest to that estimate.
    """
    comp_size = path.stat().st_size
    with open(path, "rb") as raw:
        raw.seek(-4, 2)
        isize = struct.unpack("<I", raw.read(4))[0]

    with open(path, "rb") as raw:
        with gzip.GzipFile(fileobj=raw) as gz:
            got = 0
            while got < GZ_SAMPLE_BYTES:
                chunk = gz.read(min(4 * 1024 * 1024, GZ_SAMPLE_BYTES - got))
                if not chunk:
                    break
                got += len(chunk)
            eof = got < GZ_SAMPLE_BYTES
            consumed = raw.tell()

    if eof:  # whole file decompressed within the sample -> exact
        return got, isize, "exact (fully decompressed)"

    ratio = got / max(consumed, 1)
    rough = comp_size * ratio
    k = round((rough - isize) / 2 ** 32)
    est = max(k, 0) * 2 ** 32 + isize
    return est, isize, (f"estimate: ratio {ratio:.2f}x from first {got / 2**20:.0f} MiB, "
                        f"snapped to gzip ISIZE mod 2^32 (rough={rough / GB:.2f} GB)")


def inspect_gz(out: Tee, path: Path, n_lines: int) -> int:
    member = path.name[:-3] if path.name.endswith(".gz") else path.name
    comp = path.stat().st_size
    est, isize, note = gzip_uncompressed_estimate(path)
    out(f"  member: {member}  (gzip holds a single stream)")
    out(f"    compressed size        : {comp / GB:.3f} GB")
    out(f"    uncompressed size      : {est / GB:.3f} GB  [{note}]")
    out(f"    compression method     : 8 (deflate; gzip is always deflate) "
        f"[zip codes: 8=deflate, 12=bzip2, 14=lzma]")
    with gzip.open(path, "rb") as fh:
        lines = read_head(fh, n_lines)
    report_sample(out, detect_source(path.name), lines)
    return est


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect the first lines of raw LANL files.")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--n-lines", type=int, default=10)
    ap.add_argument("--out", default="reports/audit/step1_inspect.txt")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out = Tee()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils.paths import rel
    out(f"LANL raw data inspection  (data-dir={rel(data_dir)}, n-lines={args.n_lines})")
    out("=" * 78)

    if not data_dir.is_dir():
        out(f"ERROR: data dir not found: {data_dir}")
        files = []
    else:
        files = sorted(list(data_dir.glob("*.zip")) + list(data_dir.glob("*.gz")))
        if not files:
            out("No *.zip or *.gz files found.")

    total = 0
    for path in files:
        out("")
        out(f"FILE: {path.name}   size on disk: {path.stat().st_size / GB:.3f} GB")
        try:
            if path.suffix.lower() == ".zip":
                total += inspect_zip(out, path, args.n_lines)
            else:
                total += inspect_gz(out, path, args.n_lines)
        except (zipfile.BadZipFile, OSError, EOFError, ValueError, struct.error) as e:
            out(f"  ERROR reading {path.name}: {type(e).__name__}: {e} -- skipping")

    out("")
    out("=" * 78)
    out(f"Total uncompressed size (all files): {total / GB:.2f} GB")
    usage_root = data_dir if data_dir.exists() else Path(".")
    free = shutil.disk_usage(usage_root).free
    out(f"Free disk space on drive of {usage_root}: {free / GB:.2f} GB")
    if free < 1.5 * total:
        out(f"WARNING: free space ({free / GB:.2f} GB) < 1.5 x total uncompressed "
            f"({1.5 * total / GB:.2f} GB)")
    else:
        out(f"Disk check OK: free space >= 1.5 x total uncompressed ({1.5 * total / GB:.2f} GB)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out.lines) + "\n", encoding="utf-8")
    print(f"\nSaved report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
