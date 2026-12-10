"""Verify the portable data package (hashes + dataset shape checks on 3 hours).

    python verify_package.py --package /kaggle/input/lanl-anomaly-windows --repo /kaggle/working/lanl-anomaly
--package must contain manifest.json and the extracted data/ and configs/ folders (or the zip, which is extracted to
--extract-to first). --repo is a clone of the project code (for the shape checks).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SHAPE_CHECK = r'''
import sys, numpy as np
sys.path.insert(0, ".")
from src.data.dataset import TemporalEdgeDataset, HourLoader
from src.data.feature_spec import FeatureSpec
fs = FeatureSpec(); L = HourLoader(cache_size=0)
ds = TemporalEdgeDataset("test_T1", mode="score", window=1)
for i in (0, len(ds) // 2, len(ds) - 1):
    s = ds[i]; h = s["context"][-1]
    assert h.proc_tokens.shape[1] == fs.dims()["proc_seq_positions"] and h.dns_tokens.shape[1] == fs.dims()["dns_seq_positions"]
    assert tuple(h.flow_x.shape[1:]) == (60, fs.dim("flows_bin")) and h.edge_index.shape[0] == 2
    assert h.node_x.shape[0] == h.n_hosts and h.edge_attr.shape[0] == h.edge_index.shape[1]
    assert s["target"]["n_edges"] > 0
    print("hour", s["t"], "ok:", h.n_hosts, "hosts,", h.edge_index.shape[1], "context edges,", s["target"]["n_edges"], "target edges")
print("SHAPE CHECK PASS")
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--extract-to", default=None)
    a = ap.parse_args()
    pkg = Path(a.package)
    man = json.loads((pkg / "manifest.json").read_text())
    root = pkg
    if not (pkg / "data").exists() and (pkg / man["zip"]).exists():
        root = Path(a.extract_to or "extracted")
        with zipfile.ZipFile(pkg / man["zip"]) as z:
            z.extractall(root)
    bad = [rel for rel, v in man["files"].items() if not (root / rel).exists() or sha256(root / rel) != v["sha256"]]
    print(f"hash check: {len(man['files']) - len(bad)}/{len(man['files'])} files OK")
    if bad:
        print("BAD:", bad[:10])
        return 1
    env = dict(os.environ, LANL_DATA_ROOT=str((root / "data").resolve()), PYTHONWARNINGS="ignore")
    return subprocess.run([sys.executable, "-c", SHAPE_CHECK], cwd=a.repo, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
