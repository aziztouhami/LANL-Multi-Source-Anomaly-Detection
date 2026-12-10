"""Load configs/features.yaml and expose ordered feature names and dimensions (used by step 6 and the Dataset)."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
from src.utils import paths as _P  # noqa: E402
DEFAULT = _P.config("features.yaml")

# block name -> path of keys into the yaml to the {dim, features} node
BLOCKS = {
    "time": ("time_features",),
    "edge": ("auth_graph", "edge_features"),
    "node": ("auth_graph", "node_features"),
    "proc_scalars": ("proc", "scalars"),
    "dns_scalars": ("dns", "scalars"),
    "flows_bin": ("flows", "bin_features"),
    "flows_scalars": ("flows", "scalars"),
    "masks": ("masks",),
}


class FeatureSpec:
    def __init__(self, path: str | Path = DEFAULT):
        self.path = Path(path)
        self.raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.validate()

    def _node(self, block: str) -> dict:
        n = self.raw
        for k in BLOCKS[block]:
            n = n[k]
        return n

    def names(self, block: str) -> list[str]:
        return [f["name"] for f in self._node(block)["features"]]

    def transforms(self, block: str) -> list[str]:
        return [f["transform"] for f in self._node(block)["features"]]

    def dim(self, block: str) -> int:
        return len(self.names(block))

    def dims(self) -> dict[str, int]:
        d = {b: self.dim(b) for b in BLOCKS}
        d["proc_seq_positions"] = self.raw["proc"]["sequence"]["positions"]
        d["proc_seq_channels"] = len(self.raw["proc"]["sequence"]["channels"])
        d["dns_seq_positions"] = self.raw["dns"]["sequence"]["positions"]
        d["flows_bins"] = self.raw["flows"]["bins"]
        return d

    @property
    def split_hash(self) -> str:
        return self.raw["split_hash"]

    def validate(self) -> None:
        for b in BLOCKS:
            node = self._node(b)
            names = [f["name"] for f in node["features"]]
            if node["dim"] != len(names):
                raise ValueError(f"{b}: declared dim {node['dim']} != {len(names)} features")
            if len(set(names)) != len(names):
                raise ValueError(f"{b}: duplicate feature names")
            bad = [f["name"] for f in node["features"] if f["transform"] not in ("log1p", "none")]
            if bad:
                raise ValueError(f"{b}: unknown transform for {bad}")
        for s, L in (("proc", "length"), ("dns", "length")):
            seq = self.raw[s]["sequence"]
            if seq["positions"] != seq[L] + int(seq["cls_prepended"]):
                raise ValueError(f"{s}: positions != length + CLS")

    def table(self) -> list[dict]:
        """Flat (block, index, name, transform, description) rows."""
        return [{"block": b, "index": i, "name": f["name"], "transform": f["transform"], "description": f["description"]}
                for b in BLOCKS for i, f in enumerate(self._node(b)["features"])]
