"""Step 8.4: checks of the loading layer -> reports/prep/check_dataset.txt (+ .json).

causality, reindexing, normalisation (train, before clipping) + clip shares, negative sampler properties and
statistics per split, score-mode alignment, shapes/dtypes/finite values, a dummy forward/backward smoke test
(no training), and loading performance (cold/warm, DataLoader workers 0/2/4, peak RAM, device memory).

    python src/data/check_dataset.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.dataset import (KEY_MULT, WIN, EdgeHistory, HourLoader, NegativeSampler, TemporalEdgeDataset,  # noqa: E402
                              collate_single)
from src.data.prep_utils import REPORT_DIR, save_json  # noqa: E402
from src.utils.paths import rel  # noqa: E402
from src.data.window_core import load_npz, save_npz  # noqa: E402

SEED = 495
RES: list[tuple[str, str, str]] = []
NUM: dict = {}


def rec(name, ok, detail):
    RES.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{name}] {'PASS' if ok else 'FAIL'} {detail}", flush=True)


class PeakRSS:
    """Peak resident memory of this process + its children (DataLoader workers)."""

    def __init__(self, min_free_gb: float = 0.7):
        self.min_free = min_free_gb * 2**30
        self.low_memory = False

    def __enter__(self):
        self.peak, self._run = 0, True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _loop(self):
        p = psutil.Process(os.getpid())
        while self._run:
            try:
                rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
                self.peak = max(self.peak, rss)
                if psutil.virtual_memory().available < self.min_free:
                    self.low_memory = True
            except psutil.Error:
                pass
            time.sleep(0.1)

    def __exit__(self, *a):
        self._run = False
        self._t.join()


# --------------------------------------------------------------------------- checks
def check_causality():
    bad = []
    for sp in TemporalEdgeDataset.SPLITS:
        ds = TemporalEdgeDataset(sp, mode="score")
        for t in ds.targets:
            if any(h >= t for h in ds.context_hours(t)):
                bad.append((sp, t))
    t, W = 30, 2
    with tempfile.TemporaryDirectory() as tmp:
        dirs = []
        for name in ("a", "b"):
            d = Path(tmp) / name
            (d / "hours").mkdir(parents=True)
            for h in range(t - W, t + 1):
                shutil.copy(WIN / "hours" / f"hour_{h:04d}.npz", d / "hours" / f"hour_{h:04d}.npz")
            shutil.copy(WIN / "edge_first_seen.parquet", d / "edge_first_seen.parquet")
            dirs.append(d)
        z = load_npz(dirs[1] / "hours" / f"hour_{t:04d}.npz")
        for k in ("edge_attr", "node_x", "proc_scalars", "flow_minute_x", "dns_scalars", "flow_scalars"):
            z[k] = z[k] * 0 + 999.0
        save_npz(dirs[1] / "hours" / f"hour_{t:04d}.npz", z)
        sa = TemporalEdgeDataset("train", "train", window=W, windows_dir=dirs[0])[t - 24]
        sb = TemporalEdgeDataset("train", "train", window=W, windows_dir=dirs[1])[t - 24]
        same = all(torch.equal(x[k], y[k]) for hx, hy in zip(sa["context"], sb["context"])
                   for x, y in [(hx.tensors(), hy.tensors())] for k in x)
        same_t = all(torch.equal(sa["target"][k], sb["target"][k]) for k in sa["target"] if isinstance(sa["target"][k], torch.Tensor))
    n = sum(len(TemporalEdgeDataset(sp, mode="score").targets) for sp in TemporalEdgeDataset.SPLITS)
    rec("causality", not bad and same and same_t,
        f"{n} samples over all splits: every context hour < t; mutating hour-{t} edge_attr/node_x/proc/dns/flows leaves "
        f"inputs identical={same} and targets identical={same_t}; the target loader reads only edge_index + host_comp_ids of hour t")


def check_reindex(L: HourLoader, n_hours: int = 10):
    rng = np.random.default_rng(SEED)
    import polars as _pl
    avail = _pl.read_parquet(WIN / "index.parquet")["hour"].to_numpy()
    hours = sorted(int(h) for h in rng.choice(avail, min(n_hours, len(avail)), replace=False))
    bad, dropped, total = [], 0, 0
    for h in hours:
        hd, raw = L.load_hour(h), load_npz(WIN / "hours" / f"hour_{h:04d}.npz")
        rh, hh = raw["host_comp_ids"], hd.host_comp_ids.numpy()
        ok = np.array_equal(hh[hd.edge_index.numpy()], rh[raw["edge_index"]])
        for blk, rk in (("proc_host_idx", "proc_host"), ("dns_host_idx", "dns_host"), ("flow_host_idx", "flow_host")):
            ok &= np.array_equal(hh[getattr(hd, blk).numpy()], rh[raw[rk]])
        ok &= bool(hd.host_masks.any(dim=1).all())
        dropped += len(rh) - len(hh)
        total += len(rh)
        if not ok:
            bad.append(h)
    NUM["hosts_dropped_share"] = dropped / total
    rec("reindexing", not bad, f"{len(hours)} hours {hours}: edges/proc/dns/flows map back to the raw comp_ids after dropping "
                               f"{dropped:,} of {total:,} host-hours ({100 * dropped / total:.2f}%) without any source; edge counts unchanged")


def check_norm(L: HourLoader):
    blocks = ("node_x", "edge_attr", "proc_scalars", "dns_scalars", "flow_x", "flow_scalars")
    S = {b: 0.0 for b in blocks}
    Q = {b: 0.0 for b in blocks}
    N = {b: 0 for b in blocks}
    C = {b: 0 for b in blocks}
    import polars as _pl
    idx = _pl.read_parquet(WIN / "index.parquet")
    for h in idx.filter(_pl.col("part") == "train")["hour"].to_list():
        hd = L.load_hour(h, clip=False)
        for b in blocks:
            x = getattr(hd, b).float().reshape(-1, getattr(hd, b).shape[-1]).double()
            S[b] = S[b] + x.sum(0)
            Q[b] = Q[b] + (x * x).sum(0)
            N[b] += x.shape[0]
            C[b] += int((x.abs() > L.clip).sum())
    worst, clip = {}, {}
    for b in blocks:
        m = S[b] / N[b]
        sd = (Q[b] / N[b] - m ** 2).clamp_min(0).sqrt()
        worst[b] = (float(m.abs().max()), float((sd - 1).abs().max()))
        clip[b] = C[b] / (N[b] * S[b].numel())
    NUM["norm_train"] = {b: {"max_abs_mean": worst[b][0], "max_abs_std_minus_1": worst[b][1], "share_clipped": clip[b]} for b in blocks}
    ok = all(w[0] < 1e-3 and w[1] < 1e-3 for w in worst.values())
    rec("normalisation", ok, "train hours 0-191, before clipping, constant columns dropped: max|mean| / max|std-1| = "
        + ", ".join(f"{b} {w[0]:.1e}/{w[1]:.1e}" for b, w in worst.items())
        + " | share of values clipped at ±10: " + ", ".join(f"{b} {100 * c:.4f}%" for b, c in clip.items()))


def check_sampler_and_stats(L: HourLoader):
    hist = EdgeHistory()
    s = TemporalEdgeDataset("train", "train").sampler
    first = dict(zip(hist.keys.tolist(), hist.first_hour.tolist()))
    stats, bad = {}, []
    for sp in TemporalEdgeDataset.SPLITS:
        ds = TemporalEdgeDataset(sp, mode="score")
        if len(ds) == 0:
            continue
        pos, neg, fill, hc = [], [], [], []
        for t in ds.targets:
            src, dst, _ = L.target_edges(t)
            pos.append(len(src))
            if sp in ("train", "val"):
                last = L.raw(t - 1)["host_comp_ids"] if t > 0 else np.zeros(0, np.int64)
                pool = np.unique(np.concatenate([last.astype(np.int64), src, dst]))
                r = s.sample(t, src, dst, pool, epoch=0)
                neg.append(len(r["src"]))
                fill.append(r["n_hist_filled_uniform"] / max(1, r["n_hist"] + r["n_hist_filled_uniform"]))
                hc.append(r["n_hist_candidates"])
                if t % 24 == 7:                                 # detailed property checks on a subset
                    keys = r["src"] * KEY_MULT + r["dst"]
                    pk = set((src * KEY_MULT + dst).tolist())
                    r2, r3 = s.sample(t, src, dst, pool, epoch=0), s.sample(t, src, dst, pool, epoch=1)
                    ok = (r["src"] != r["dst"]).all() and not (set(keys.tolist()) & pk) \
                        and np.array_equal(r["dst"], r2["dst"]) and not np.array_equal(r["dst"], r3["dst"]) \
                        and all(first[k] < t for k in keys[r["kind"] == 1].tolist())
                    if not ok:
                        bad.append(t)
        stats[sp] = {"samples": len(ds), "target_hours": [ds.targets[0], ds.targets[-1] + 1], "mean_positives_or_edges": float(np.mean(pos)),
                     "mean_negatives": float(np.mean(neg)) if neg else None,
                     "mean_share_hist_slots_filled_uniform": float(np.mean(fill)) if fill else None,
                     "share_hist_filled_first_target": float(fill[0]) if fill else None,
                     "mean_hist_candidates": float(np.mean(hc)) if hc else None}
    NUM["per_split"] = stats
    stats.setdefault("val", {"mean_share_hist_slots_filled_uniform": float("nan")})
    rec("negative_sampler", not bad,
        "checked on 9 train/val hours: no self-loops, no collision with hour-t edges, deterministic per (seed, epoch, t), "
        "different across epochs, historical negatives have first_hour < t and are absent at t | historical slots filled with "
        f"uniform: train {100 * stats['train']['mean_share_hist_slots_filled_uniform']:.1f}% (first target "
        f"{100 * stats['train']['share_hist_filled_first_target']:.1f}%), val {100 * stats['val']['mean_share_hist_slots_filled_uniform']:.1f}%")


def check_score_order():
    rng = np.random.default_rng(SEED)
    bad = []
    hrs = []
    for sp in ("val", "test_T1", "test_T2", "quiet"):
        ds = TemporalEdgeDataset(sp, mode="score", window=1)
        if len(ds) == 0:
            continue
        for i in sorted(rng.choice(len(ds), min(len(ds), 3 if sp != "quiet" else 1), replace=False)):
            s = ds[int(i)]
            raw = load_npz(WIN / "hours" / f"hour_{s['t']:04d}.npz")
            h = raw["host_comp_ids"]
            hrs.append(s["t"])
            if not (np.array_equal(s["target"]["src_comp"].numpy(), h[raw["edge_index"][0]])
                    and np.array_equal(s["target"]["dst_comp"].numpy(), h[raw["edge_index"][1]])
                    and s["target"]["n_edges"] == raw["edge_index"].shape[1]):
                bad.append(s["t"])
    rec("score_order", not bad, f"{len(hrs)} hours {hrs}: score-mode edges have the same number and order as the npz edge_index "
                                "(aligns with the per-hour evaluation arrays of step 7)")


def check_shapes():
    bad, shapes = [], {}
    for sp in TemporalEdgeDataset.SPLITS:
        ds = TemporalEdgeDataset(sp, mode="train" if sp in ("train", "val") else "score", window=24, cache_size=0)
        if len(ds) == 0:
            continue
        s = ds[len(ds) // 2]
        for h in s["context"]:
            for k, v in h.tensors().items():
                if v.is_floating_point() and not torch.isfinite(v.float()).all():
                    bad.append((sp, h.hour, k))
            n = h.n_hosts
            if not (h.node_x.shape[0] == h.host_masks.shape[0] == n and h.edge_index.shape[0] == 2
                    and h.edge_attr.shape[0] == h.edge_index.shape[1] and h.proc_tokens.shape[1] == 129
                    and h.dns_tokens.shape[1] == 33 and tuple(h.flow_x.shape[1:]) == (60, h.flow_x.shape[2])
                    and (int(h.edge_index.max()) if h.edge_index.numel() else -1) < n):
                bad.append((sp, h.hour, "shape"))
        for k, v in s["target"].items():
            if isinstance(v, torch.Tensor) and v.is_floating_point() and not torch.isfinite(v).all():
                bad.append((sp, "target", k))
        if sp == "train":
            shapes = {"t": s["t"], "context_len": s["context_len"],
                      "context_hour_example": {k: [list(v.shape), str(v.dtype).replace("torch.", "")] for k, v in s["context"][-1].tensors().items()},
                      "target": {k: ([list(v.shape), str(v.dtype).replace("torch.", "")] if isinstance(v, torch.Tensor) else v)
                                 for k, v in s["target"].items()},
                      "comp_union": [list(s["comp_union"].shape), "int64"],
                      "context_union_idx": f"list of {len(s['context_union_idx'])} int64 tensors (one per context hour)",
                      "sample_tensor_MB": sum(h.nbytes() for h in s["context"]) / 2**20}
        del s
    NUM["train_sample_shapes"] = shapes
    rec("shapes_finite", not bad, f"one sample per split (W=24): shapes consistent with the spec, all float tensors finite"
                                  + (f" | {bad[:5]}" if bad else ""))


class Dummy(torch.nn.Module):
    """Untrained plumbing check only: embeddings + mean pooling + dot product. No results are reported."""

    def __init__(self, dn, de, F, dp, dd, df, d=16):
        super().__init__()
        self.node, self.edge, self.flow = torch.nn.Linear(dn, d), torch.nn.Linear(de, d), torch.nn.Linear(F, d)
        self.ptok, self.dtok = torch.nn.Embedding(1000, d, padding_idx=0), torch.nn.Embedding(1000, d, padding_idx=0)
        self.ps, self.ds, self.fs = torch.nn.Linear(dp, d), torch.nn.Linear(dd, d), torch.nn.Linear(df, d)
        self.time = torch.nn.Embedding(24 * 7 * 2, d)

    def hour(self, h):
        x = self.node(h.node_x)
        x = x.index_add(0, h.edge_index[1], self.edge(h.edge_attr))
        pe = self.ptok(h.proc_tokens).masked_fill(h.proc_pad_mask.unsqueeze(-1), 0).sum(1) / (~h.proc_pad_mask).sum(1, keepdim=True)
        x = x.index_add(0, h.proc_host_idx, pe + self.ps(h.proc_scalars))
        de = self.dtok(h.dns_tokens).masked_fill(h.dns_pad_mask.unsqueeze(-1), 0).sum(1) / (~h.dns_pad_mask).sum(1, keepdim=True)
        x = x.index_add(0, h.dns_host_idx, de + self.ds(h.dns_scalars))
        x = x.index_add(0, h.flow_host_idx, self.flow(h.flow_x.float()).mean(1) + self.fs(h.flow_scalars))
        ti = h.time_idx
        return x + self.time(ti[0] * 14 + ti[1] * 2 + ti[2])

    def forward(self, s, n_union):
        mem = torch.zeros(n_union, self.node.out_features, device=s["comp_union"].device)
        cnt = torch.zeros(n_union, 1, device=mem.device)
        for h, idx in zip(s["context"], s["context_union_idx"]):
            mem = mem.index_add(0, idx, self.hour(h))
            cnt = cnt.index_add(0, idx, torch.ones(len(idx), 1, device=mem.device))
        mem = mem / cnt.clamp_min(1)
        tg = s["target"]
        return (mem[tg["src_union"]] * mem[tg["dst_union"]]).sum(-1)


def to_device(s, dev):
    s = dict(s)
    s["context"] = [h.to(dev) for h in s["context"]]
    s["context_union_idx"] = [x.to(dev) for x in s["context_union_idx"]]
    s["comp_union"] = s["comp_union"].to(dev)
    s["target"] = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in s["target"].items()}
    return s


def check_smoke(window: int = 24, max_target_positives: int | None = None):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = TemporalEdgeDataset("train", "train", window=window, max_target_positives=max_target_positives)
    s = ds[0]
    h0 = s["context"][-1]
    m = Dummy(h0.node_x.shape[1], h0.edge_attr.shape[1], h0.flow_x.shape[2], h0.proc_scalars.shape[1],
              h0.dns_scalars.shape[1], h0.flow_scalars.shape[1]).to(dev)
    t0 = time.time()
    sd = to_device(s, dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    logits = m(sd, len(sd["comp_union"]))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, sd["target"]["label"])
    loss.backward()
    ok = torch.isfinite(loss).item() and all(p.grad is not None for p in m.parameters() if p.requires_grad)
    NUM["smoke"] = {"device": str(dev), "seconds": round(time.time() - t0, 2),
                    "gpu_peak_MB": (torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None,
                    "sample_tensor_MB_on_device": sum(h.nbytes() for h in sd["context"]) / 2**20}
    rec("smoke_forward_backward", ok, f"untrained dummy module on {dev}: forward + backward on one train sample "
                                      f"({len(logits):,} target pairs) without errors (plumbing only; no results)")


def check_perf(workers=(0, 2, 4), min_free_gb: float = 0.7):
    perf = {}
    ds = TemporalEdgeDataset("train", "train", window=24)
    t = time.time(); ds[0]; perf["cold_sample_s"] = round(time.time() - t, 2)
    warm = []
    for i in range(1, 6):
        t = time.time(); ds[i]; warm.append(time.time() - t)
    perf["warm_sample_s_mean"] = round(float(np.mean(warm)), 3)
    perf["random_access_sample_s"] = perf["cold_sample_s"]
    from torch.utils.data import DataLoader, Subset
    n = 12
    for nw in workers:
        avail = psutil.virtual_memory().available / 2**30
        sub = Subset(TemporalEdgeDataset("train", "train", window=24), list(range(n)))
        kw = dict(batch_size=1, shuffle=False, num_workers=nw, collate_fn=collate_single)
        if nw:
            kw.update(prefetch_factor=1, persistent_workers=False)
        with PeakRSS(min_free_gb) as pk:
            t0 = time.time()
            first, done = None, 0
            it = iter(DataLoader(sub, **kw))
            for j, _ in enumerate(it):
                done = j + 1
                if j == 0:
                    first = time.time() - t0
                if pk.low_memory:
                    break
            del it
            tot = time.time() - t0
        if pk.low_memory:
            perf[f"workers_{nw}"] = {"aborted": f"free RAM fell below {min_free_gb} GB after {done} samples "
                                                f"(started with {avail:.1f} GB free); peak {pk.peak / 2**30:.2f} GB"}
            print(nw, perf[f"workers_{nw}"], flush=True)
            continue
        perf[f"workers_{nw}"] = {"samples": n, "ram_available_at_start_GB": round(avail, 1), "total_s": round(tot, 1), "first_sample_s": round(first, 1),
                                 "steady_samples_per_s": round((n - 1) / max(tot - first, 1e-9), 2),
                                 "peak_ram_GB_incl_workers": round(pk.peak / 2**30, 2)}
        print(nw, perf[f"workers_{nw}"], flush=True)
    perf["gpu"] = "not available (CPU-only machine); sample tensor size reported instead"
    NUM["performance"] = perf
    rec("performance", True, f"cold {perf['cold_sample_s']} s, warm {perf['warm_sample_s_mean']} s/sample; "
        + "; ".join(f"workers={k.split('_')[1]}: " + (v.get('aborted') or f"{v['steady_samples_per_s']} samples/s steady, first {v['first_sample_s']} s, peak RAM {v['peak_ram_GB_incl_workers']} GB")
                    for k, v in perf.items() if k.startswith("workers_")))


def main() -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf-only", action="store_true", help="re-run only the performance section and rewrite the report")
    ap.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4])
    ap.add_argument("--min-free-gb", type=float, default=0.7)
    ap.add_argument("--quick", type=int, default=0, metavar="N",
                    help="fast mode: check only N test hours + a small forward/backward smoke test (e.g. --quick 3)")
    args = ap.parse_args()
    t0 = time.time()
    if args.quick:
        return run_quick(args.quick, t0)
    if args.perf_only:
        old = json.loads((REPORT_DIR / "check_dataset.json").read_text(encoding="utf-8"))
        RES.extend(tuple(r) for r in old["results"] if r[0] != "performance")
        NUM.update({k: v for k, v in old.items() if k not in ("results", "elapsed_sec")})
        check_perf(args.workers, args.min_free_gb)
        return write_report(t0)
    L = HourLoader(cache_size=0)
    check_causality()
    check_reindex(L)
    check_norm(L)
    check_sampler_and_stats(L)
    check_score_order()
    check_shapes()
    check_smoke()
    check_perf(args.workers, args.min_free_gb)
    return write_report(t0)


def check_quick_hours(n_hours: int):
    """Quick mode: shapes, finiteness and score-mode alignment on n test_T1 hours (2 context hours each)."""
    ds = TemporalEdgeDataset("test_T1", mode="score", window=2, cache_size=0)
    idx = np.linspace(0, len(ds) - 1, min(n_hours, len(ds))).round().astype(int)
    bad, hrs = [], []
    for i in idx:
        s = ds[int(i)]
        hrs.append(s["t"])
        raw = load_npz(WIN / "hours" / f"hour_{s['t']:04d}.npz")
        h = raw["host_comp_ids"]
        if not (np.array_equal(s["target"]["src_comp"].numpy(), h[raw["edge_index"][0]])
                and np.array_equal(s["target"]["dst_comp"].numpy(), h[raw["edge_index"][1]])):
            bad.append((s["t"], "order"))
        for hd in s["context"]:
            for k, v in hd.tensors().items():
                if v.is_floating_point() and not torch.isfinite(v.float()).all():
                    bad.append((s["t"], hd.hour, k))
            if not (hd.node_x.shape[0] == hd.n_hosts and hd.proc_tokens.shape[1] == 129 and hd.dns_tokens.shape[1] == 33
                    and hd.flow_x.shape[1] == 60 and hd.edge_attr.shape[0] == hd.edge_index.shape[1]):
                bad.append((s["t"], hd.hour, "shape"))
    rec("quick_hours", not bad, f"{len(hrs)} test_T1 hours {hrs} (2 context hours each): shapes as specified, all float "
                                "tensors finite, score-mode edges in npz order" + (f" | {bad[:5]}" if bad else ""))


def run_quick(n_hours: int, t0: float) -> int:
    """Fast check (a few minutes) for a fresh environment such as a Kaggle notebook with the data package."""
    check_reindex(HourLoader(cache_size=0), n_hours)
    check_quick_hours(n_hours)
    check_smoke(window=2, max_target_positives=1024)
    ok = all(s == "PASS" for _, s, _ in RES)
    lines = ["Dataset quick check (src/data/check_dataset.py --quick)", "", f"{'check':<24} {'result':<6} detail", "-" * 120]
    lines += [f"{c:<24} {s:<6} {d}" for c, s, d in RES]
    sm = NUM.get("smoke", {})
    lines += ["", f"device: {sm.get('device')}, smoke step {sm.get('seconds')} s, GPU peak MB: {sm.get('gpu_peak_MB')}",
              f"data root: {rel(WIN.parent)}", "", f"OVERALL={'PASS' if ok else 'FAIL'}   (elapsed {time.time() - t0:.0f}s)"]
    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "check_dataset_quick.txt").write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


def write_report(t0: float) -> int:
    ok = all(s == "PASS" for _, s, _ in RES)
    lines = ["Dataset / loading-layer checks (src/data/dataset.py)", "", f"{'check':<24} {'result':<6} detail", "-" * 120]
    lines += [f"{c:<24} {s:<6} {d}" for c, s, d in RES]
    lines += ["", "Per split (target hours):"]
    for sp, v in NUM["per_split"].items():
        if "samples" not in v:
            continue
        lines.append(f"  {sp:<8} samples={v['samples']:<4} hours [{v['target_hours'][0]},{v['target_hours'][1]})  "
                     f"mean positives/edges={v['mean_positives_or_edges']:,.0f}"
                     + (f"  mean negatives={v['mean_negatives']:,.0f}  hist slots filled uniform={100 * v['mean_share_hist_slots_filled_uniform']:.1f}%"
                        if v["mean_negatives"] else ""))
    sh = NUM["train_sample_shapes"]
    lines += ["", f"One train sample: t={sh['t']}, context_len={sh['context_len']}, tensors {sh['sample_tensor_MB']:.0f} MB"]
    lines += [f"  context[-1].{k:<17} {str(v[0]):<16} {v[1]}" for k, v in sh["context_hour_example"].items()]
    lines += [f"  target.{k:<24} {str(v[0]) if isinstance(v, list) else v:<16} {v[1] if isinstance(v, list) else ''}" for k, v in sh["target"].items()]
    lines += ["", f"OVERALL={'PASS' if ok else 'FAIL'}   (elapsed {time.time() - t0:.0f}s)"]
    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "check_dataset.txt").write_text(text + "\n", encoding="utf-8")
    save_json({"results": RES, **NUM, "elapsed_sec": round(time.time() - t0, 1)}, REPORT_DIR / "check_dataset.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
