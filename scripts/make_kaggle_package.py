"""Build deliverables/kaggle_data/: a portable data package for GPU training (e.g. a private Kaggle dataset).

Contents of lanl-anomaly-data.zip (stored, no recompression -- the .npz files are already compressed):
  data/windows/{hours/*.npz, index.parquet, host_hour_index.parquet, edge_first_seen.parquet, *_meta.json}
  data/vocab/*, data/mappings/*, data/labels/**   (labels are for EVALUATION ONLY)
  configs/*.yaml
plus manifest.json (sha256 + size of every file), verify_package.py and dataset-metadata.json (Kaggle CLI).

    python scripts/make_kaggle_package.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "kaggle_data"


def files() -> list[Path]:
    w = ROOT / "data" / "windows"
    fs = sorted((w / "hours").glob("hour_*.npz"))
    fs += [w / n for n in ("index.parquet", "host_hour_index.parquet", "edge_first_seen.parquet",
                           "edge_first_seen_meta.json", "windows_meta.json")]
    for d in ("vocab", "mappings", "labels"):
        fs += sorted(p for p in (ROOT / "data" / d).rglob("*") if p.is_file() and p.name != ".gitkeep")
    fs += sorted((ROOT / "configs").glob("*.yaml"))
    return fs


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fs = files()
    manifest = {}
    zp = OUT / "lanl-anomaly-data.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in fs:
            rel = p.relative_to(ROOT).as_posix()
            z.write(p, rel)
            manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    total = sum(v["bytes"] for v in manifest.values())
    (OUT / "manifest.json").write_text(json.dumps({"files": manifest, "n_files": len(manifest), "total_bytes": total,
                                                   "zip": zp.name, "zip_bytes": zp.stat().st_size}, indent=1), encoding="utf-8")
    shutil.copy(ROOT / "scripts" / "verify_package.py", OUT / "verify_package.py")
    (OUT / "dataset-metadata.json").write_text(json.dumps({"title": "lanl-anomaly-windows", "id": "<your-kaggle-username>/lanl-anomaly-windows",
                                                           "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    print(f"{len(manifest)} files, {total / 2**30:.2f} GB -> {zp} ({zp.stat().st_size / 2**30:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
