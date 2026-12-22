"""Step 8: PyTorch loading layer -- HourData, load_hour, NegativeSampler, TemporalEdgeDataset.

Core rule (causality): a sample for target hour t = CONTEXT hours [t-W, t-1] (all sources, all features) + TARGET
hour t, of which ONLY the edge list (src_comp, dst_comp) is read (np.load is lazy per array: the target loader opens
only `host_comp_ids` and `edge_index` of hour t). Context hours before hour 0 are simply absent (context_len < W).

Training objective in mode "train": self-supervised edge existence at hour t (positives = edges that exist at t,
label 1; sampled non-edges, label 0). These are NOT red-team labels: this module never touches the evaluation ground truth.

Windows note: everything is picklable (no lambdas, caches are dropped when pickled to DataLoader workers).
"""
from __future__ import annotations

import pickle
from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from src.data.feature_spec import FeatureSpec
from src.data.normalize import Normalizer
from src.data.window_core import PART_CODES

ROOT = Path(__file__).resolve().parents[2]
from src.utils import paths as _P  # noqa: E402
WIN = _P.WINDOWS
KEY_MULT = 1 << 20
PAD, UNK, CLS = 0, 1, 2
PART_NAMES = {v: k for k, v in PART_CODES.items()}
NORM_BLOCK = {"node_x": "node_x", "edge_attr": "edge_attr", "proc_scalars": "proc_scalars", "dns_scalars": "dns_scalars",
              "flow_x": "flow_minute_x", "flow_scalars": "flow_scalars"}


def load_dataset_config() -> dict:
    return yaml.safe_load(_P.config("dataset.yaml").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- HourData
@dataclass
class HourData:
    hour: int
    part: str
    host_comp_ids: torch.Tensor      # [n] long, global comp_id of each local host
    node_x: torch.Tensor             # [n, Dn] float
    host_masks: torch.Tensor         # [n, 4] bool  (auth, proc, flows, dns)
    source_available: torch.Tensor   # [4] bool
    time_idx: torch.Tensor           # [3] long (hour_of_day, day_of_week, is_low_volume_day)
    edge_index: torch.Tensor         # [2, E] long (local)
    edge_attr: torch.Tensor          # [E, De] float
    proc_tokens: torch.Tensor        # [n_p, L_p+1] int32 (config), CLS at 0, PAD after
    proc_start_end: torch.Tensor     # [n_p, L_p+1] int32
    proc_user_cat: torch.Tensor      # [n_p, L_p+1] int32
    proc_pad_mask: torch.Tensor      # [n_p, L_p+1] bool, True = padding (key_padding_mask convention)
    proc_host_idx: torch.Tensor      # [n_p] long (local host index)
    proc_scalars: torch.Tensor       # [n_p, 5] float
    dns_tokens: torch.Tensor         # [n_d, L_d+1] int32
    dns_pad_mask: torch.Tensor       # [n_d, L_d+1] bool
    dns_host_idx: torch.Tensor       # [n_d] long
    dns_scalars: torch.Tensor        # [n_d, 3] float
    flow_x: torch.Tensor             # [n_f, 60, F] float16 (config; dense, inactive minutes = normalised zero)
    flow_host_idx: torch.Tensor      # [n_f] long
    flow_scalars: torch.Tensor       # [n_f, 3] float

    @property
    def n_hosts(self) -> int:
        return int(self.host_comp_ids.shape[0])

    def tensors(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name) for f in fields(self) if isinstance(getattr(self, f.name), torch.Tensor)}

    def nbytes(self) -> int:
        return sum(t.element_size() * t.nelement() for t in self.tensors().values())

    def to(self, device) -> "HourData":
        kw = {f.name: (getattr(self, f.name).to(device) if isinstance(getattr(self, f.name), torch.Tensor) else getattr(self, f.name))
              for f in fields(self)}
        return HourData(**kw)

    def to_pyg(self):
        from torch_geometric.data import Data
        d = Data(x=self.node_x, edge_index=self.edge_index, edge_attr=self.edge_attr, num_nodes=self.n_hosts)
        for k, v in self.tensors().items():
            if k not in ("node_x", "edge_index", "edge_attr"):
                setattr(d, k, v)
        d.hour, d.part = self.hour, self.part
        return d


# --------------------------------------------------------------------------- loader
class HourLoader:
    """load_hour(h) with the configs/dataset.yaml decisions applied, plus a small LRU cache."""

    def __init__(self, windows_dir: Path = WIN, cache_size: int = 32, cfg: dict | None = None):
        self.dir = Path(windows_dir)
        self.cfg = cfg or load_dataset_config()
        dec = self.cfg["decisions"]
        self.spec = FeatureSpec()
        self.norm = Normalizer()
        self.clip = float(dec["clip_normalized"]["value"])
        self.drop_hosts = bool(dec["drop_hosts_without_any_source"]["value"])
        drop = dec["drop_constant_features"]["features"] if dec["drop_constant_features"]["value"] else {}
        self.keep_cols = {}
        for blk, nb in NORM_BLOCK.items():
            names = self.norm.stats["blocks"][nb]["features"]
            self.keep_cols[blk] = np.array([i for i, n in enumerate(names) if n not in set(drop.get(nb, []))], dtype=np.int64)
        self.kept_names = {blk: [self.norm.stats["blocks"][NORM_BLOCK[blk]]["features"][i] for i in idx]
                           for blk, idx in self.keep_cols.items()}
        dt = dec.get("tensor_dtypes", {})
        self.flow_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(dt.get("flow_x"), torch.float32)
        self.tok_np = np.int32 if dt.get("token_ids") == "int32" else np.int64
        self.L_proc = self.spec.raw["proc"]["sequence"]["length"]
        self.L_dns = self.spec.raw["dns"]["sequence"]["length"]
        self.cache_size = cache_size
        self._cache: OrderedDict[int, HourData] = OrderedDict()
        self.hits = self.misses = 0

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_cache"] = OrderedDict()          # never ship the cache to worker processes
        return s

    def _path(self, h: int) -> Path:
        return self.dir / "hours" / f"hour_{h:04d}.npz"

    def _norm(self, blk: str, x: np.ndarray, clip: bool = True) -> np.ndarray:
        y = self.norm(NORM_BLOCK[blk], x)[..., self.keep_cols[blk]]
        return np.clip(y, -self.clip, self.clip) if clip else y

    def _pad(self, offsets: np.ndarray, L: int, *channels: np.ndarray, cls: int | None = CLS) -> tuple[list[np.ndarray], np.ndarray]:
        n = len(offsets) - 1
        lens = np.diff(offsets)
        rows = np.repeat(np.arange(n), lens)
        cols = 1 + np.arange(offsets[-1]) - np.repeat(offsets[:-1], lens)
        outs = []
        for i, ch in enumerate(channels):
            a = np.full((n, L + 1), PAD, dtype=self.tok_np)
            if i == 0 and cls is not None:
                a[:, 0] = cls
            a[rows, cols] = ch
            outs.append(a)
        mask = np.ones((n, L + 1), dtype=bool)
        mask[:, 0] = False
        mask[rows, cols] = False
        return outs, mask

    def raw(self, h: int) -> dict:
        with np.load(self._path(h)) as z:
            return {k: z[k] for k in z.files}

    def load_hour(self, h: int, clip: bool = True) -> HourData:
        if clip and h in self._cache:
            self._cache.move_to_end(h)
            self.hits += 1
            return self._cache[h]
        self.misses += 1
        a = self.raw(h)
        hm = a["host_masks"]
        keep = hm.any(axis=1) if self.drop_hosts else np.ones(len(hm), bool)
        new = np.cumsum(keep) - 1
        for k in ("edge_index", "proc_host", "dns_host", "flow_host"):
            if a[k].size and not keep[a[k]].all():
                raise AssertionError(f"hour {h}: {k} refers to a dropped host")
        ei = new[a["edge_index"]]
        assert ei.shape == a["edge_index"].shape, "edge count changed by host dropping"
        p_tok, p_mask = self._pad(a["proc_offsets"], self.L_proc, a["proc_tokens"], a["proc_start_end"], a["proc_user_cat"])
        d_tok, d_mask = self._pad(a["dns_offsets"], self.L_dns, a["dns_tokens"])
        nf, F = len(a["flow_host"]), a["flow_minute_x"].shape[1]
        flows = np.zeros((nf, 60, F), np.float32)
        flows[a["flow_minute_host"], a["flow_minute"].astype(np.int64)] = a["flow_minute_x"]
        meta = a["meta"]
        hd = HourData(
            hour=int(meta[0]), part=PART_NAMES.get(int(meta[2]), "out_of_scope"),
            host_comp_ids=torch.from_numpy(a["host_comp_ids"][keep].astype(np.int64)),
            node_x=torch.from_numpy(self._norm("node_x", a["node_x"][keep], clip)),
            host_masks=torch.from_numpy(hm[keep]), source_available=torch.from_numpy(a["source_available"].copy()),
            time_idx=torch.from_numpy(a["time_features"].astype(np.int64)),
            edge_index=torch.from_numpy(ei.astype(np.int64)), edge_attr=torch.from_numpy(self._norm("edge_attr", a["edge_attr"], clip)),
            proc_tokens=torch.from_numpy(p_tok[0]), proc_start_end=torch.from_numpy(p_tok[1]), proc_user_cat=torch.from_numpy(p_tok[2]),
            proc_pad_mask=torch.from_numpy(p_mask), proc_host_idx=torch.from_numpy(new[a["proc_host"]].astype(np.int64)),
            proc_scalars=torch.from_numpy(self._norm("proc_scalars", a["proc_scalars"], clip)),
            dns_tokens=torch.from_numpy(d_tok[0]), dns_pad_mask=torch.from_numpy(d_mask),
            dns_host_idx=torch.from_numpy(new[a["dns_host"]].astype(np.int64)),
            dns_scalars=torch.from_numpy(self._norm("dns_scalars", a["dns_scalars"], clip)),
            flow_x=torch.from_numpy(self._norm("flow_x", flows, clip)).to(self.flow_dtype if clip else torch.float32), flow_host_idx=torch.from_numpy(new[a["flow_host"]].astype(np.int64)),
            flow_scalars=torch.from_numpy(self._norm("flow_scalars", a["flow_scalars"], clip)))
        if clip and self.cache_size > 0:
            self._cache[h] = hd
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return hd

    def target_edges(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ONLY the edge list of hour t (global comp ids, npz order) + hour t's host ids. No hour-t feature is read."""
        with np.load(self._path(t)) as z:            # lazy: only these two arrays are decompressed
            hosts, ei = z["host_comp_ids"], z["edge_index"]
        return hosts[ei[0]].astype(np.int64), hosts[ei[1]].astype(np.int64), hosts.astype(np.int64)


# --------------------------------------------------------------------------- negatives
class EdgeHistory:
    """Edges sorted by first_hour (from data/windows/edge_first_seen.parquet)."""

    def __init__(self, path: Path = WIN / "edge_first_seen.parquet"):
        df = pl.read_parquet(path, columns=["key", "first_hour"]).sort("first_hour", "key")
        self.keys = df["key"].to_numpy().astype(np.int64)
        self.first_hour = df["first_hour"].to_numpy().astype(np.int64)

    def seen_before(self, t: int) -> np.ndarray:
        return self.keys[: np.searchsorted(self.first_hour, t, side="left")]


class PairHistory:
    """How often and how recently a directed pair connected BEFORE hour t, for any pair (also pairs that never did).

    Every (pair, hour) of the windows is one sorted integer, so "hours before t" is a binary search: hours >= t can
    never be counted. Built from edge lists only; no feature and no fitted statistic is involved.
    """

    DIM = 3
    SPAN = 1 << 10                                   # more than the 888 hours of the windows

    def __init__(self, windows_dir: Path = WIN):
        codes = []
        for path in sorted((Path(windows_dir) / "hours").glob("hour_*.npz")):
            hour = int(path.stem.split("_")[1])
            with np.load(path) as z:
                hosts, ei = z["host_comp_ids"].astype(np.int64), z["edge_index"]
            codes.append((hosts[ei[0]] * KEY_MULT + hosts[ei[1]]) * self.SPAN + hour)
        self.codes = np.sort(np.concatenate(codes)) if codes else np.zeros(0, np.int64)

    def counts(self, t: int, src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(number of earlier hours with this pair, hours since the last one; t + 1 when there is none)"""
        base = (src.astype(np.int64) * KEY_MULT + dst) * self.SPAN
        end = np.searchsorted(self.codes, base + t)
        count = end - np.searchsorted(self.codes, base)
        since = np.full(len(base), t + 1, np.int64)
        seen = count > 0
        since[seen] = t - (self.codes[end[seen] - 1] - base[seen])
        return count, since

    def features(self, t: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """[m, 3] in [0, 1]: never seen, how often, how long ago. Scaled by t because the history keeps growing."""
        count, since = self.counts(t, src, dst)
        scale = np.log1p(t + 1)
        return np.stack([count == 0, np.log1p(count) / scale, np.log1p(since) / scale], axis=1).astype(np.float32)


class NegativeSampler:
    """k uniform negatives per positive (destination corrupted among the candidate pool) + k_hist historical negatives
    per positive (edges first seen before t, absent at t). Deterministic in (seed, epoch, t)."""

    def __init__(self, history: EdgeHistory, k_uniform: int = 5, k_hist: int = 5, seed: int = 0, max_rounds: int = 50):
        self.h, self.k, self.kh, self.seed, self.max_rounds = history, k_uniform, k_hist, seed, max_rounds

    def _uniform(self, rng, src: np.ndarray, pool: np.ndarray, pos_keys_sorted: np.ndarray):
        dst = pool[rng.integers(0, len(pool), size=len(src))]
        for _ in range(self.max_rounds):
            bad = (dst == src) | _isin_sorted(src * KEY_MULT + dst, pos_keys_sorted)
            if not bad.any():
                break
            dst[bad] = pool[rng.integers(0, len(pool), size=int(bad.sum()))]
        ok = ~((dst == src) | _isin_sorted(src * KEY_MULT + dst, pos_keys_sorted))
        return src[ok], dst[ok], int((~ok).sum())

    def sample(self, t: int, pos_src: np.ndarray, pos_dst: np.ndarray, pool: np.ndarray, epoch: int = 0,
               exclude_keys: np.ndarray | None = None) -> dict:
        """exclude_keys: keys of ALL edges existing at t (defaults to the given positives); negatives never hit them."""
        rng = np.random.default_rng([self.seed, epoch, t])
        pos_keys = np.unique(pos_src * KEY_MULT + pos_dst if exclude_keys is None else exclude_keys)
        n = len(pos_src)
        us, ud, u_drop = self._uniform(rng, np.repeat(pos_src, self.k), pool, pos_keys)
        cand = self.h.seen_before(t)
        cand = cand[~_isin_sorted(cand, pos_keys)]
        need = self.kh * n
        take = min(need, len(cand))
        pick = np.sort(rng.choice(len(cand), size=take, replace=False)) if take else np.zeros(0, np.int64)
        hk = cand[pick]
        hs, hd = hk // KEY_MULT, hk % KEY_MULT
        fill = need - take
        fs, fd, f_drop = self._uniform(rng, pos_src[rng.integers(0, n, size=fill)] if fill and n else np.zeros(0, np.int64), pool, pos_keys)
        src = np.concatenate([us, hs, fs]).astype(np.int64)
        dst = np.concatenate([ud, hd, fd]).astype(np.int64)
        kind = np.concatenate([np.zeros(len(us), np.int8), np.ones(len(hs), np.int8), np.full(len(fs), 2, np.int8)])
        return {"src": src, "dst": dst, "kind": kind, "n_uniform": len(us), "n_hist": len(hs), "n_hist_filled_uniform": len(fs),
                "n_hist_candidates": int(len(cand)), "n_dropped": u_drop + f_drop}


def _isin_sorted(x: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    if len(sorted_keys) == 0:
        return np.zeros(len(x), bool)
    i = np.searchsorted(sorted_keys, x)
    i[i >= len(sorted_keys)] = 0
    return sorted_keys[i] == x


# --------------------------------------------------------------------------- dataset
class TemporalEdgeDataset(torch.utils.data.Dataset):
    SPLITS = ("train", "val", "test_T1", "test_T2", "test", "quiet")

    def __init__(self, split: str, mode: str = "train", window: int | None = None, cache_size: int | None = None,
                 seed: int = 0, epoch: int = 0, windows_dir: Path = WIN, history_path: Path | None = None,
                 max_target_positives: int | None = None, pair_history: PairHistory | None = None):
        self.pair_history = pair_history                     # adds target["pair_features"] when given
        if split not in self.SPLITS:
            raise ValueError(split)
        if mode not in ("train", "score"):
            raise ValueError(mode)
        cfg = load_dataset_config()
        dec = cfg["decisions"]
        splits = yaml.safe_load(_P.config("splits.yaml").read_text(encoding="utf-8"))["parts"]
        self.split, self.mode, self.seed, self.epoch = split, mode, seed, epoch
        self.W = int(window if window is not None else dec["context"]["window_hours"])
        self.loader = HourLoader(windows_dir, cache_size=cache_size if cache_size is not None else self.W + 2, cfg=cfg)
        if split == "train":
            lo, hi = dec["loss_hours"]["train"]
        elif split == "val":
            lo, hi = dec["loss_hours"]["validation"]
        else:
            lo, hi = splits[split]["start_hour"], splits[split]["end_hour"]
        self.targets = list(range(lo, hi))
        ns = dec["negative_sampling"]
        self.sampler = NegativeSampler(EdgeHistory(history_path or Path(windows_dir) / "edge_first_seen.parquet"),
                                       ns["k_uniform"], ns["k_historical"], seed) if mode == "train" else None
        mtp = dec.get("max_target_positives", {}).get("value")
        self.max_target_positives = int(max_target_positives if max_target_positives is not None else (mtp or 0)) or None
        # only target hours that exist in the window files (a debug build covers fewer days)
        avail = set(pl.read_parquet(Path(windows_dir) / "index.parquet", columns=["hour"])["hour"].to_list())             if (Path(windows_dir) / "index.parquet").exists() else None
        if avail is not None:
            self.targets = [t for t in self.targets if t in avail]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.targets)

    def context_hours(self, t: int) -> list[int]:
        return list(range(max(0, t - self.W), t))

    def __getitem__(self, i: int) -> dict:
        t = self.targets[i]
        ctx_h = self.context_hours(t)
        assert all(h < t for h in ctx_h), "causality violated"
        context = [self.loader.load_hour(h) for h in ctx_h]
        src, dst, hosts_t = self.loader.target_edges(t)
        out = {"t": t, "split": self.split, "mode": self.mode, "context_hours": ctx_h, "context_len": len(ctx_h),
               "window": self.W, "context": context}
        if self.mode == "score":
            tsrc, tdst = src, dst
            out["target"] = {"src_comp": torch.from_numpy(src), "dst_comp": torch.from_numpy(dst), "n_edges": len(src)}
        else:
            # candidate pool for uniform negatives: hosts of the last context hour (after host dropping) U endpoints of hour t
            last = context[-1].host_comp_ids.numpy() if context else np.zeros(0, np.int64)
            pool = np.unique(np.concatenate([last, src, dst]))
            all_keys = np.unique(src * KEY_MULT + dst)
            n_all = len(src)
            if self.max_target_positives and len(src) > self.max_target_positives:
                rng = np.random.default_rng([self.seed, self.epoch, t, 1])
                keep = np.sort(rng.choice(len(src), size=self.max_target_positives, replace=False))
                src, dst = src[keep], dst[keep]
            neg = self.sampler.sample(t, src, dst, pool, self.epoch, exclude_keys=all_keys)
            tsrc = np.concatenate([src, neg["src"]])
            tdst = np.concatenate([dst, neg["dst"]])
            label = np.concatenate([np.ones(len(src), np.float32), np.zeros(len(neg["src"]), np.float32)])
            kind = np.concatenate([np.full(len(src), -1, np.int8), neg["kind"]])
            out["target"] = {"src_comp": torch.from_numpy(tsrc), "dst_comp": torch.from_numpy(tdst), "label": torch.from_numpy(label),
                             "kind": torch.from_numpy(kind), "n_pos": len(src), "n_pos_total": n_all,
                             **{k: v for k, v in neg.items() if k.startswith("n_")}}
        if self.pair_history is not None:
            out["target"]["pair_features"] = torch.from_numpy(self.pair_history.features(t, tsrc, tdst))
        # global alignment: union of comp ids involved + index maps
        union = np.unique(np.concatenate([h.host_comp_ids.numpy() for h in context] + [tsrc, tdst]))
        out["comp_union"] = torch.from_numpy(union)
        out["context_union_idx"] = [torch.from_numpy(np.searchsorted(union, h.host_comp_ids.numpy())) for h in context]
        out["target"]["src_union"] = torch.from_numpy(np.searchsorted(union, tsrc))
        out["target"]["dst_union"] = torch.from_numpy(np.searchsorted(union, tdst))
        return out


def collate_single(batch: list[dict]) -> dict:
    """batch_size=1: a sample is already one hour + its context."""
    assert len(batch) == 1
    return batch[0]


def collate_list(batch: list[dict]) -> list[dict]:
    """batch_size>1: keep samples separate (different host sets per hour)."""
    return list(batch)
