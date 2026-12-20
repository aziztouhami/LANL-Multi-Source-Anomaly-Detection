"""Tiny synthetic HourData / samples for model and training tests (no data/ folder needed).

They follow the same contract as src/data/dataset.py: one proc / dns / flow record per host that has that source,
host_masks consistent with those records, CLS token at position 0, padding = True in the masks, and the
comp_union / context_union_idx / src_union / dst_union index maps built exactly like TemporalEdgeDataset.__getitem__.
"""
import numpy as np
import torch

from src.data.dataset import HourData

SMALL_CONFIG = {
    "auth": {"node_dim": 4, "edge_dim": 3, "hidden_dim": 8, "num_layers": 2, "dropout": 0.0},
    "process": {"vocab_size": 10, "start_end_size": 3, "user_cat_size": 8, "scalar_dim": 5, "max_length": 6,
                "hidden_dim": 8, "num_heads": 2, "num_layers": 1, "feedforward_dim": 16, "dropout": 0.0, "chunk_size": 4},
    "dns": {"vocab_size": 10, "scalar_dim": 3, "max_length": 5, "hidden_dim": 8, "dropout": 0.0},
    "flows": {"input_dim": 4, "scalar_dim": 3, "num_bins": 60, "conv_channels": 4, "hidden_dim": 8, "dropout": 0.0},
    "fusion": {"input_dim": 8, "num_sources": 4, "hidden_dim": 8, "dropout": 0.0},
    "temporal": {"input_dim": 8, "hidden_dim": 8, "num_layers": 1, "dropout": 0.0},
    "edge_scorer": {"embedding_dim": 8, "hidden_dim": 8, "dropout": 0.0},
}


def _sequences(rng, n: int, length: int, vocab: int):
    """n token sequences of `length` positions: CLS (2) first, 1..length-1 real tokens, then PAD (0)."""
    tokens = np.zeros((n, length), np.int32)
    mask = np.ones((n, length), bool)
    for i in range(n):
        k = rng.integers(1, length)                  # real tokens after CLS
        tokens[i, 0] = 2
        tokens[i, 1:k + 1] = rng.integers(3, vocab, size=k)
        mask[i, :k + 1] = False
    return tokens, mask


def fake_hour(hour: int, comp_ids, seed: int = 0) -> HourData:
    """One hour over the given global computer ids (sorted, unique)."""
    rng = np.random.default_rng([seed, hour])
    comp_ids = np.asarray(sorted(comp_ids), np.int64)
    n = len(comp_ids)
    c = SMALL_CONFIG
    masks = np.zeros((n, 4), bool)
    masks[:, 0] = True                               # every host has auth
    masks[:, 1] = rng.random(n) < 0.7                # proc
    masks[:, 2] = rng.random(n) < 0.5                # flows
    masks[:, 3] = rng.random(n) < 0.4                # dns
    src = rng.integers(0, n, size=3 * n)
    dst = (src + rng.integers(1, n, size=3 * n)) % n   # never a self-loop
    pairs = np.unique(np.stack([src, dst], 1), axis=0)

    p_idx, d_idx, f_idx = (np.flatnonzero(masks[:, j]) for j in (1, 3, 2))
    p_tok, p_mask = _sequences(rng, len(p_idx), c["process"]["max_length"], c["process"]["vocab_size"])
    d_tok, d_mask = _sequences(rng, len(d_idx), c["dns"]["max_length"], c["dns"]["vocab_size"])
    p_se = np.where(p_mask, 0, rng.integers(1, 3, size=p_tok.shape)).astype(np.int32)
    p_uc = np.where(p_mask, 0, rng.integers(1, 8, size=p_tok.shape)).astype(np.int32)
    f = lambda *shape: torch.from_numpy(rng.standard_normal(shape).astype(np.float32))  # noqa: E731
    return HourData(
        hour=hour, part="train", host_comp_ids=torch.from_numpy(comp_ids),
        node_x=f(n, c["auth"]["node_dim"]), host_masks=torch.from_numpy(masks),
        source_available=torch.ones(4, dtype=torch.bool), time_idx=torch.tensor([hour % 24, 0, 0]),
        edge_index=torch.from_numpy(pairs.T.copy()), edge_attr=f(len(pairs), c["auth"]["edge_dim"]),
        proc_tokens=torch.from_numpy(p_tok), proc_start_end=torch.from_numpy(p_se), proc_user_cat=torch.from_numpy(p_uc),
        proc_pad_mask=torch.from_numpy(p_mask), proc_host_idx=torch.from_numpy(p_idx),
        proc_scalars=f(len(p_idx), c["process"]["scalar_dim"]),
        dns_tokens=torch.from_numpy(d_tok), dns_pad_mask=torch.from_numpy(d_mask), dns_host_idx=torch.from_numpy(d_idx),
        dns_scalars=f(len(d_idx), c["dns"]["scalar_dim"]),
        flow_x=f(len(f_idx), 60, c["flows"]["input_dim"]).to(torch.float16), flow_host_idx=torch.from_numpy(f_idx),
        flow_scalars=f(len(f_idx), c["flows"]["scalar_dim"]),
    )


def fake_sample(t: int, window: int = 3, n_comps: int = 12, n_pos: int = 10, n_neg: int = 20, seed: int = 0,
                extra_target_comps=()) -> dict:
    """A TemporalEdgeDataset-like sample for target hour t: `window` context hours + labelled candidate edges."""
    rng = np.random.default_rng([seed, t, 99])
    context = []
    for h in range(max(0, t - window), t):
        hr = np.random.default_rng([seed, h, 7])
        comps = np.sort(hr.choice(np.arange(100, 100 + n_comps + 4), size=n_comps, replace=False))
        context.append(fake_hour(h, comps, seed))
    pool = np.unique(np.concatenate([h.host_comp_ids.numpy() for h in context] + [np.asarray(extra_target_comps, np.int64)]))
    n = n_pos + n_neg
    tsrc = rng.choice(pool, size=n)
    tdst = rng.choice(pool, size=n)
    tsrc[: len(extra_target_comps)] = extra_target_comps      # computers seen only at the target hour
    label = np.r_[np.ones(n_pos, np.float32), np.zeros(n_neg, np.float32)]
    union = np.unique(np.concatenate([h.host_comp_ids.numpy() for h in context] + [tsrc, tdst]))
    return {
        "t": t, "context": context, "context_hours": [h.hour for h in context], "comp_union": torch.from_numpy(union),
        "context_union_idx": [torch.from_numpy(np.searchsorted(union, h.host_comp_ids.numpy())) for h in context],
        "target": {"src_comp": torch.from_numpy(tsrc), "dst_comp": torch.from_numpy(tdst), "label": torch.from_numpy(label),
                   "src_union": torch.from_numpy(np.searchsorted(union, tsrc)),
                   "dst_union": torch.from_numpy(np.searchsorted(union, tdst)), "n_edges": n},
    }
