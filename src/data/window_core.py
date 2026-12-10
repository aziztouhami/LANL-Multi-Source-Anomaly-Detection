"""Step 6 core: build all encoder blocks for ONE hour (pure function) + causal running state + npz I/O.

build_hour(frames, hour, state, ctx) -> (arrays, delta)
    frames: {"auth","proc","flows","dns"} polars DataFrames of data/clean rows of that hour, in file order
            (proc/dns/flows already joined with their train-fitted vocab / port-bucket columns, see prepare_day)
    state:  running causal state from all EARLIER hours (never the current one)
    delta:  what this hour adds to the state; apply_delta(state, delta) is called only after the hour is written.

Feature names and order come from configs/features.yaml via FeatureSpec; nothing is hard-coded here except
how each named feature is computed.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from src.data.feature_spec import FeatureSpec

PART_CODES = {"train": 0, "val": 1, "test_T1": 2, "test_T2": 3, "quiet": 4}
SOURCES = ("auth", "proc", "flows", "dns")
KEY_MULT = 1 << 20           # edge key = src * 2^20 + dst (comp ids < 2^20)
UNK = 1


# --------------------------------------------------------------------------- context
@dataclass
class Ctx:
    spec: FeatureSpec
    enums: dict
    proc_vocab: pl.DataFrame      # proc_id, token_idx
    dns_vocab: pl.DataFrame       # resolved_comp, token_idx
    port_map: pl.DataFrame        # port_id, bucket_idx, port_is_anon
    buckets: list[str]
    parts: dict                   # splits.yaml parts
    n_comps: int
    L_proc: int
    L_dns: int

    @staticmethod
    def load(root: Path, vocab_dir: Path, map_dir: Path) -> "Ctx":
        import json
        import yaml
        from src.utils import paths as _P
        spec = FeatureSpec(_P.config("features.yaml"))
        enums = json.loads((map_dir / "enums.json").read_text(encoding="utf-8"))
        pm = pl.read_parquet(vocab_dir / "port_bucket_map.parquet").join(
            pl.read_parquet(map_dir / "ports.parquet", columns=["port_id", "port_is_anon"]), on="port_id")
        buckets = [b["bucket"] for b in json.loads((vocab_dir / "port_buckets.json").read_text())["buckets"]]
        parts = yaml.safe_load(_P.config("splits.yaml").read_text(encoding="utf-8"))["parts"]
        return Ctx(spec=spec, enums=enums,
                   proc_vocab=pl.read_parquet(vocab_dir / "proc_vocab.parquet", columns=["proc_id", "token_idx"]),
                   dns_vocab=pl.read_parquet(vocab_dir / "dns_vocab.parquet", columns=["resolved_comp", "token_idx"]),
                   port_map=pm.select("port_id", "bucket_idx", "port_is_anon"), buckets=buckets, parts=parts,
                   n_comps=pl.read_parquet(map_dir / "computers.parquet", columns=["comp_id"]).height,
                   L_proc=spec.raw["proc"]["sequence"]["length"], L_dns=spec.raw["dns"]["sequence"]["length"])

    def part_of_hour(self, h: int) -> str:
        for p in PART_CODES:
            v = self.parts[p]
            if v["start_hour"] <= h < v["end_hour"]:
                return p
        return "out_of_scope"


# --------------------------------------------------------------------------- state
def empty_state(n_comps: int) -> dict:
    return {"edges": pl.DataFrame(schema={"key": pl.Int64, "prior": pl.Int32}),
            "nodes": np.zeros(n_comps, dtype=np.int32), "next_hour": 0}


def apply_delta(state: dict, delta: dict) -> dict:
    """Add this hour's active edges/nodes (+1 hour each). Called AFTER the hour is written."""
    if delta["hour"] != state["next_hour"]:
        raise RuntimeError(f"state expects hour {state['next_hour']}, got {delta['hour']} (hours must be strictly sequential)")
    keys = pl.DataFrame({"key": delta["edge_keys"], "prior": np.ones(len(delta["edge_keys"]), dtype=np.int32)})
    state["edges"] = (pl.concat([state["edges"], keys]).group_by("key").agg(pl.col("prior").sum()).sort("key"))
    state["nodes"][delta["node_ids"]] += 1
    state["next_hour"] = delta["hour"] + 1
    return state


# --------------------------------------------------------------------------- day preparation
def prepare_day(frames: dict[str, pl.DataFrame], ctx: Ctx) -> dict[str, pl.DataFrame]:
    """Attach train-fitted lookups once per day (token ids, port buckets, minute)."""
    out = dict(frames)
    if "proc" in frames:
        out["proc"] = frames["proc"].join(ctx.proc_vocab, on="proc_id", how="left", maintain_order="left").with_columns(
            pl.col("token_idx").fill_null(UNK).cast(pl.Int16))
    if "dns" in frames:
        out["dns"] = frames["dns"].join(ctx.dns_vocab, on="resolved_comp", how="left", maintain_order="left").with_columns(
            pl.col("token_idx").fill_null(UNK).cast(pl.Int16))
    if "flows" in frames:
        pm = ctx.port_map.rename({"port_id": "dst_port_id", "bucket_idx": "dst_bucket", "port_is_anon": "dst_anon"})
        out["flows"] = frames["flows"].join(pm, on="dst_port_id", how="left", maintain_order="left").with_columns(
            ((pl.col("time") % 3600) // 60).cast(pl.Int8).alias("minute"))
    return out


# --------------------------------------------------------------------------- helpers
def _code_exprs(names: list[str], prefix: str, col: str, enum: dict) -> dict[str, pl.Expr]:
    return {f"{prefix}_{v}": (pl.col(col) == c).sum() for v, c in enum.items() if f"{prefix}_{v}" in names}


def _select(df: pl.DataFrame, names: list[str]) -> np.ndarray:
    if df.height == 0:
        return np.zeros((0, len(names)), dtype=np.float32)
    return df.select([pl.col(n).cast(pl.Float32) for n in names]).to_numpy().astype(np.float32, copy=False)


def stride_keep(rank: pl.Expr, n: pl.Expr, L: int) -> pl.Expr:
    """True for rows kept by the deterministic stride subsampling (keeps first and last; all rows if n <= L).
    kept indices: idx_k = (2k(n-1) + (L-1)) // (2(L-1)), k = 0..L-1 (exact integer round-half-up)."""
    k = (2 * rank * (L - 1) + (n - 1)) // (2 * (n - 1))
    idx = (2 * k * (n - 1) + (L - 1)) // (2 * (L - 1))
    return (n <= L) | (idx == rank)


def stride_indices(n: int, L: int) -> np.ndarray:
    """Reference (numpy) version of the kept indices, used by tests."""
    if n <= L:
        return np.arange(n)
    k = np.arange(L, dtype=np.int64)
    return (2 * k * (n - 1) + (L - 1)) // (2 * (L - 1))


# --------------------------------------------------------------------------- blocks
def _auth(a: pl.DataFrame, hour: int, state: dict, ctx: Ctx):
    E, spec = ctx.enums, ctx.spec
    en, nn = spec.names("edge"), spec.names("node")
    succ, fail = E["outcome"]["Success"], E["outcome"]["Fail"]
    t0 = hour * 3600
    nl = a.filter(~pl.col("is_self_loop"))
    sl = a.filter(pl.col("is_self_loop"))

    ex = {"n_events": pl.len(), "n_success": (pl.col("outcome") == succ).sum(), "n_fail": (pl.col("outcome") == fail).sum(),
          "n_distinct_src_userdom": pl.col("src_userdom").n_unique(), "n_distinct_dst_userdom": pl.col("dst_userdom").n_unique(),
          "first_offset_h": (pl.col("time").min() - t0) / 3600.0, "last_offset_h": (pl.col("time").max() - t0) / 3600.0}
    ex |= _code_exprs(en, "auth_type", "auth_type", E["auth_type"])
    ex |= _code_exprs(en, "logon_type", "logon_type", E["logon_type"])
    ex |= _code_exprs(en, "auth_orient", "auth_orient", E["auth_orient"])
    ex |= _code_exprs(en, "src_user_cat", "src_user_cat", E["user_category"])
    missing = [n for n in en if n not in ex and n != "edge_prior_hours"]
    if missing:
        raise KeyError(f"no implementation for edge features {missing}")
    edges = (nl.group_by("src_comp", "dst_comp").agg([ex[n].alias(n) for n in en if n in ex])
             .sort("src_comp", "dst_comp")
             .with_columns((pl.col("src_comp").cast(pl.Int64) * KEY_MULT + pl.col("dst_comp")).alias("key")))
    edges = (edges.join(state["edges"], on="key", how="left", maintain_order="left")
             .with_columns(pl.col("prior").fill_null(0).alias("edge_prior_hours")))

    # node features from auth
    nex = {"n_selfloop": pl.len()}
    nex |= _code_exprs(nn, "selfloop_auth_orient", "auth_orient", E["auth_orient"])
    nex |= _code_exprs(nn, "selfloop_logon_type", "logon_type", E["logon_type"])
    selfn = sl.group_by(pl.col("src_comp").alias("comp")).agg([v.alias(k) for k, v in nex.items()])
    outn = nl.group_by(pl.col("src_comp").alias("comp")).agg(
        pl.len().alias("n_out_events"), (pl.col("outcome") == fail).sum().alias("n_out_fail"),
        pl.col("dst_comp").n_unique().alias("n_distinct_dst"))
    inn = nl.group_by(pl.col("dst_comp").alias("comp")).agg(
        pl.len().alias("n_in_events"), (pl.col("outcome") == fail).sum().alias("n_in_fail"),
        pl.col("src_comp").n_unique().alias("n_distinct_src"))
    users = (pl.concat([a.select(pl.col(c).alias("comp"), pl.col(u).alias("ud"))
                        for c in ("src_comp", "dst_comp") for u in ("src_userdom", "dst_userdom")])
             .group_by("comp").agg(pl.col("ud").n_unique().alias("n_distinct_users")))
    comps = users.select("comp").sort("comp")             # every computer touched by auth this hour
    node = comps
    for f in (selfn, outn, inn, users):
        node = node.join(f, on="comp", how="left", maintain_order="left")
    node = node.with_columns(pl.Series("node_prior_hours", state["nodes"][node["comp"].to_numpy()]))
    missing = [n for n in nn if n not in node.columns]
    if missing:
        raise KeyError(f"no implementation for node features {missing}")
    node = node.fill_null(0)
    return edges, node, edges["key"].to_numpy(), comps["comp"].to_numpy()


def _seq(df: pl.DataFrame, comp_col: str, L: int, channels: list[str], scal: dict[str, pl.Expr]):
    if df.height == 0:
        return np.zeros(0, np.int32), np.zeros(1, np.int64), {c: np.zeros(0, np.int16) for c in channels}, pl.DataFrame()
    d = df.with_columns(pl.int_range(pl.len()).over(comp_col).alias("_r"), pl.len().over(comp_col).alias("_n"))
    kept = d.filter(stride_keep(pl.col("_r").cast(pl.Int64), pl.col("_n").cast(pl.Int64), L)).sort(comp_col, maintain_order=True)
    sc = df.group_by(comp_col).agg([v.alias(k) for k, v in scal.items()]).sort(comp_col)
    counts = kept.group_by(comp_col).agg(pl.len().alias("k")).sort(comp_col)
    offsets = np.concatenate([[0], np.cumsum(counts["k"].to_numpy())]).astype(np.int64)
    seqs = {c: kept[c].cast(pl.Int16).to_numpy() for c in channels}
    return sc[comp_col].to_numpy(), offsets, seqs, sc


def _flows(f: pl.DataFrame, ctx: Ctx):
    names = ctx.spec.names("flows_bin")
    P = ctx.enums["protocol"]
    proto = {"tcp": P.get("6"), "udp": P.get("17"), "icmp": P.get("1")}

    def proto_exprs(prefix):
        known = [c for c in proto.values() if c is not None]
        return [(pl.col("protocol") == proto["tcp"]).sum().alias(f"{prefix}tcp"),
                (pl.col("protocol") == proto["udp"]).sum().alias(f"{prefix}udp"),
                (pl.col("protocol") == proto["icmp"]).sum().alias(f"{prefix}icmp"),
                (~pl.col("protocol").is_in(known)).sum().alias(f"{prefix}other")]
    out = f.group_by(pl.col("src_comp").alias("comp"), "minute").agg(
        [pl.len().alias("out_n_flows"), pl.col("bytes").sum().alias("out_bytes"), pl.col("packets").sum().alias("out_packets"),
         pl.col("dst_comp").n_unique().alias("out_n_distinct_dst"), pl.col("dst_anon").sum().alias("out_n_anon_dstport"),
         pl.col("duration").sum().alias("out_duration_sum")]
        + [(pl.col("dst_bucket") == i).sum().alias(f"out_bucket_{b}") for i, b in enumerate(ctx.buckets)]
        + proto_exprs("o_"))
    inn = f.group_by(pl.col("dst_comp").alias("comp"), "minute").agg(
        [pl.len().alias("in_n_flows"), pl.col("bytes").sum().alias("in_bytes"), pl.col("packets").sum().alias("in_packets"),
         pl.col("src_comp").n_unique().alias("in_n_distinct_src")] + proto_exprs("i_"))
    m = out.join(inn, on=["comp", "minute"], how="full", coalesce=True).fill_null(0)
    m = m.with_columns([(pl.col(f"o_{p}") + pl.col(f"i_{p}")).alias(f"proto_{p}") for p in ("tcp", "udp", "icmp", "other")])
    missing = [n for n in names if n not in m.columns]
    if missing:
        raise KeyError(f"no implementation for flow features {missing}")
    m = m.sort("comp", "minute")
    sc = m.group_by("comp").agg(pl.col("out_n_flows").sum().alias("total_flows_out"),
                                pl.col("in_n_flows").sum().alias("total_flows_in"),
                                pl.len().alias("active_minutes")).sort("comp")
    return m, sc


# --------------------------------------------------------------------------- the hour
def build_hour(frames: dict[str, pl.DataFrame], hour: int, state: dict, ctx: Ctx) -> tuple[dict, dict]:
    if state["next_hour"] != hour:
        raise RuntimeError(f"state is for hour {state['next_hour']}, cannot build hour {hour} (causality)")
    for s in SOURCES:
        df = frames[s]
        if df.height and (df["hour"].min() != hour or df["hour"].max() != hour):
            raise ValueError(f"{s} frame contains rows outside hour {hour}")
    spec = ctx.spec
    a, p, f, d = frames["auth"], frames["proc"], frames["flows"], frames["dns"]

    hosts = np.unique(np.concatenate([
        a["src_comp"].to_numpy(), a["dst_comp"].to_numpy(), p["comp"].to_numpy(), f["src_comp"].to_numpy(),
        f["dst_comp"].to_numpy(), d["src_comp"].to_numpy(), d["resolved_comp"].to_numpy()]).astype(np.int32))
    loc = lambda ids: np.searchsorted(hosts, ids).astype(np.int32)  # noqa: E731
    nh = len(hosts)

    edges, node, edge_keys, auth_comps = _auth(a, hour, state, ctx)
    node_x = np.zeros((nh, spec.dim("node")), dtype=np.float32)
    if node.height:
        node_x[loc(node["comp"].to_numpy())] = _select(node, spec.names("node"))
    edge_index = (np.stack([loc(edges["src_comp"].to_numpy()), loc(edges["dst_comp"].to_numpy())]).astype(np.int32)
                  if edges.height else np.zeros((2, 0), np.int32))
    edge_attr = _select(edges, spec.names("edge"))

    pn = spec.names("proc_scalars")
    pscal = {"n_events": pl.len(), "n_unique_procs": pl.col("proc_id").n_unique(), "n_unk": (pl.col("token_idx") == UNK).sum(),
             "n_distinct_users": pl.col("userdom").n_unique(), "was_truncated": (pl.len() > ctx.L_proc).cast(pl.Int32)}
    p_comp, p_off, p_seq, p_sc = _seq(p, "comp", ctx.L_proc, ["token_idx", "start_end", "user_cat"], {k: pscal[k] for k in pn})
    dn = spec.names("dns_scalars")
    dscal = {"n_lookups": pl.len(), "n_unique": pl.col("resolved_comp").n_unique(), "n_unk": (pl.col("token_idx") == UNK).sum()}
    d_comp, d_off, d_seq, d_sc = _seq(d, "src_comp", ctx.L_dns, ["token_idx"], {k: dscal[k] for k in dn})

    if f.height:
        fm, fsc = _flows(f, ctx)
        f_comp = fsc["comp"].to_numpy()
        flow_minute_host = np.searchsorted(f_comp, fm["comp"].to_numpy()).astype(np.int32)
        flow_minute = fm["minute"].cast(pl.Int8).to_numpy()
        flow_minute_x = _select(fm, spec.names("flows_bin"))
        flow_scalars = _select(fsc, spec.names("flows_scalars"))
    else:
        f_comp = np.zeros(0, np.int32)
        flow_minute_host, flow_minute = np.zeros(0, np.int32), np.zeros(0, np.int8)
        flow_minute_x = np.zeros((0, spec.dim("flows_bin")), np.float32)
        flow_scalars = np.zeros((0, spec.dim("flows_scalars")), np.float32)

    host_masks = np.zeros((nh, 4), dtype=bool)
    for j, ids in enumerate((auth_comps, p_comp, f_comp, d_comp)):
        if len(ids):
            host_masks[loc(ids), j] = True

    day = hour // 24
    tf = {"hour_of_day": hour % 24, "day_of_week": day % 7, "is_low_volume_day": int(day % 7 in (3, 4))}
    part = ctx.part_of_hour(hour)
    arrays = {
        "meta": np.array([hour, day, PART_CODES.get(part, -1)], dtype=np.int64),
        "time_features": np.array([tf[n] for n in spec.names("time")], dtype=np.float32),
        "source_available": np.array([frames[s].height > 0 for s in SOURCES], dtype=bool),
        "host_comp_ids": hosts, "node_x": node_x, "host_masks": host_masks,
        "edge_index": edge_index, "edge_attr": edge_attr,
        "proc_host": loc(p_comp) if len(p_comp) else np.zeros(0, np.int32), "proc_offsets": p_off,
        "proc_tokens": p_seq["token_idx"], "proc_start_end": p_seq["start_end"], "proc_user_cat": p_seq["user_cat"],
        "proc_scalars": _select(p_sc, pn) if len(p_comp) else np.zeros((0, len(pn)), np.float32),
        "dns_host": loc(d_comp) if len(d_comp) else np.zeros(0, np.int32), "dns_offsets": d_off, "dns_tokens": d_seq["token_idx"],
        "dns_scalars": _select(d_sc, dn) if len(d_comp) else np.zeros((0, len(dn)), np.float32),
        "flow_host": loc(f_comp) if len(f_comp) else np.zeros(0, np.int32), "flow_minute_host": flow_minute_host,
        "flow_minute": flow_minute, "flow_minute_x": flow_minute_x, "flow_scalars": flow_scalars,
    }
    delta = {"hour": hour, "edge_keys": edge_keys, "node_ids": auth_comps}
    return arrays, delta


# --------------------------------------------------------------------------- deterministic npz
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def save_npz(path: Path, arrays: dict) -> str:
    """Like np.savez_compressed, but with fixed zip timestamps and sorted names -> byte-identical output. Returns sha256."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(arrays):
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            with zf.open(zi, "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.ascontiguousarray(arrays[name]), allow_pickle=False)
    data = buf.getvalue()
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
