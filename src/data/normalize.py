"""Load-time normalisation of window blocks with the train-fitted stats in data/vocab/norm_stats.json.

    from src.data.normalize import apply_norm
    x = apply_norm("edge_attr", arrays["edge_attr"])        # log1p where specified, then (x - mean) / std

flow_minute_x must be passed DENSE (inactive minutes = 0), e.g. shape [n_f, 60, 27]; the stats were fitted over
all 60 bins of every host-hour with flows.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from src.utils import paths as _P  # noqa: E402
STATS = _P.VOCAB / "norm_stats.json"
BLOCKS = ("edge_attr", "node_x", "proc_scalars", "dns_scalars", "flow_minute_x", "flow_scalars")


class Normalizer:
    def __init__(self, path: Path = STATS, check_hash: bool = True):
        self.stats = json.loads(Path(path).read_text(encoding="utf-8"))
        if check_hash:
            from src.data.prep_utils import check_split_hash
            check_split_hash(self.stats, "norm_stats.json")
        self.p = {b: (np.array(s["log1p"], bool), np.array(s["mean"], np.float32), np.array(s["std"], np.float32))
                  for b, s in self.stats["blocks"].items()}

    def __call__(self, block: str, x: np.ndarray) -> np.ndarray:
        lg, mu, sd = self.p[block]
        if x.shape[-1] != len(mu):
            raise ValueError(f"{block}: last dim {x.shape[-1]} != {len(mu)} features")
        y = x.astype(np.float32, copy=True)
        if lg.any():
            y[..., lg] = np.log1p(y[..., lg])
        return (y - mu) / sd


@lru_cache(maxsize=1)
def _default() -> Normalizer:
    return Normalizer()


def apply_norm(block: str, x: np.ndarray) -> np.ndarray:
    return _default()(block, x)


def densify_flows(flow_minute_host: np.ndarray, flow_minute: np.ndarray, flow_minute_x: np.ndarray, n_f: int) -> np.ndarray:
    """Sparse active-minute rows -> dense [n_f, 60, F] (zeros for inactive minutes)."""
    out = np.zeros((n_f, 60, flow_minute_x.shape[1]), np.float32)
    out[flow_minute_host, flow_minute.astype(np.int64)] = flow_minute_x
    return out
