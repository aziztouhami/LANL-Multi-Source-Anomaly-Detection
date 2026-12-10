"""Independent, deliberately simple (and slow) pandas re-implementation of one hourly window.

Written separately from window_core.py on purpose: it shares no code with the builder except reading
the feature NAMES from features.yaml (via FeatureSpec) and the train-fitted lookup tables. Used by
verify_windows.py to recompute sampled hours from data/clean and compare every array.

Prior-hour counters are recomputed from scratch by scanning all earlier hours of auth.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.feature_spec import FeatureSpec


class Reference:
    def __init__(self, root: Path, clean_dir: Path, vocab_dir: Path, map_dir: Path):
        import yaml
        self.clean = clean_dir
        from src.utils import paths as _P
        self.spec = FeatureSpec(_P.config("features.yaml"))
        self.enums = json.loads((map_dir / "enums.json").read_text(encoding="utf-8"))
        pv = pd.read_parquet(vocab_dir / "proc_vocab.parquet")
        self.proc_tok = dict(zip(pv.proc_id, pv.token_idx))
        dv = pd.read_parquet(vocab_dir / "dns_vocab.parquet")
        self.dns_tok = dict(zip(dv.resolved_comp, dv.token_idx))
        pm = pd.read_parquet(vocab_dir / "port_bucket_map.parquet")
        self.bucket = dict(zip(pm.port_id, pm.bucket_idx))
        ports = pd.read_parquet(map_dir / "ports.parquet")
        self.anon = dict(zip(ports.port_id, ports.port_is_anon))
        self.buckets = [b["bucket"] for b in json.loads((vocab_dir / "port_buckets.json").read_text())["buckets"]]
        self.parts = yaml.safe_load(_P.config("splits.yaml").read_text(encoding="utf-8"))["parts"]
        self._prior_cache: dict[int, tuple[pd.Series, pd.Series]] = {}   # full day -> (edge hours, node hours)

    # ----------------------------------------------------------------- io
    def _read(self, src: str, day: int, cols=None) -> pd.DataFrame:
        p = self.clean / src / f"day={day:02d}" / "part.parquet"
        if not p.exists():
            return pd.DataFrame(columns=cols or [])
        return pd.read_parquet(p, columns=cols)

    def _hour(self, src: str, h: int) -> pd.DataFrame:
        df = self._read(src, h // 24)
        return df[df["hour"] == h].reset_index(drop=True) if len(df) else df

    # ----------------------------------------------------------------- causal priors (from scratch)
    def _day_presence(self, day: int, max_hour: int):
        a = self._read("auth", day, ["hour", "src_comp", "dst_comp", "is_self_loop"])
        a = a[a["hour"] < max_hour]
        e = a[~a["is_self_loop"]][["src_comp", "dst_comp", "hour"]].drop_duplicates()
        eh = e.groupby(["src_comp", "dst_comp"]).size()
        n = pd.concat([a[["src_comp", "hour"]].rename(columns={"src_comp": "c"}),
                       a[["dst_comp", "hour"]].rename(columns={"dst_comp": "c"})]).drop_duplicates()
        nh = n.groupby("c").size()
        return eh, nh

    def priors(self, h: int):
        es, ns = [], []
        for d in range(0, h // 24):
            if d not in self._prior_cache:
                self._prior_cache[d] = self._day_presence(d, 10 ** 9)
            e, n = self._prior_cache[d]
            es.append(e); ns.append(n)
        e, n = self._day_presence(h // 24, h)       # same day, strictly earlier hours
        es.append(e); ns.append(n)
        es, ns = [x for x in es if len(x)], [x for x in ns if len(x)]
        eh = pd.concat(es).groupby(level=[0, 1]).sum() if es else {}
        nh = pd.concat(ns).groupby(level=0).sum() if ns else {}
        return (eh.to_dict() if len(eh) else {}), (nh.to_dict() if len(nh) else {})

    # ----------------------------------------------------------------- the hour
    def build(self, h: int) -> dict:
        S, E = self.spec, self.enums
        a, p, f, d = (self._hour(s, h) for s in ("auth", "proc", "flows", "dns"))
        hosts = sorted(set(a.get("src_comp", [])) | set(a.get("dst_comp", [])) | set(p.get("comp", [])) |
                       set(f.get("src_comp", [])) | set(f.get("dst_comp", [])) | set(d.get("src_comp", [])) |
                       set(d.get("resolved_comp", [])))
        pos = {c: i for i, c in enumerate(hosts)}
        eprior, nprior = self.priors(h)

        # ---- edges (pandas groupby; enum counts via 0/1 indicator columns)
        en = S.names("edge")
        nl = a[~a["is_self_loop"].astype(bool)].copy() if len(a) else a
        if len(nl):
            ind = {}
            for name in en:
                for prefix, column, enum in (("auth_type_", "auth_type", "auth_type"), ("logon_type_", "logon_type", "logon_type"),
                                             ("auth_orient_", "auth_orient", "auth_orient"), ("src_user_cat_", "src_user_cat", "user_category")):
                    if name.startswith(prefix):
                        ind[name] = (nl[column] == E[enum][name[len(prefix):]]).astype(np.int64)
            nl = nl.assign(**ind, _succ=(nl["outcome"] == E["outcome"]["Success"]).astype(np.int64),
                           _fail=(nl["outcome"] == E["outcome"]["Fail"]).astype(np.int64), _one=1)
            g = nl.groupby(["src_comp", "dst_comp"], sort=True)
            agg = pd.DataFrame({"n_events": g["_one"].sum(), "n_success": g["_succ"].sum(), "n_fail": g["_fail"].sum(),
                                "n_distinct_src_userdom": g["src_userdom"].nunique(), "n_distinct_dst_userdom": g["dst_userdom"].nunique(),
                                "first_offset_h": (g["time"].min() - h * 3600) / 3600.0,
                                "last_offset_h": (g["time"].max() - h * 3600) / 3600.0})
            for name in ind:
                agg[name] = g[name].sum()
            agg["edge_prior_hours"] = [eprior.get(k, 0) for k in agg.index]
            agg = agg.reset_index()
            edge_index = np.array([[pos[x] for x in agg["src_comp"]], [pos[x] for x in agg["dst_comp"]]], np.int32).reshape(2, -1)
            edge_attr = agg[en].to_numpy(np.float64).astype(np.float32)
        else:
            edge_index, edge_attr = np.zeros((2, 0), np.int32), np.zeros((0, len(en)), np.float32)

        # ---- nodes (pandas groupby per role)
        nn = S.names("node")
        node_x = np.zeros((len(hosts), len(nn)), np.float32)
        auth_comps = sorted(set(a.get("src_comp", [])) | set(a.get("dst_comp", [])))
        if len(a):
            fail = E["outcome"]["Fail"]
            isl = a["is_self_loop"].astype(bool)
            sl, nl2 = a[isl], a[~isl]
            cols = {}
            cols["n_selfloop"] = sl.groupby("src_comp").size()
            for v, c in E["auth_orient"].items():
                cols[f"selfloop_auth_orient_{v}"] = (sl["auth_orient"] == c).groupby(sl["src_comp"]).sum()
            for v, c in E["logon_type"].items():
                cols[f"selfloop_logon_type_{v}"] = (sl["logon_type"] == c).groupby(sl["src_comp"]).sum()
            cols["n_out_events"] = nl2.groupby("src_comp").size()
            cols["n_out_fail"] = (nl2["outcome"] == fail).groupby(nl2["src_comp"]).sum()
            cols["n_distinct_dst"] = nl2.groupby("src_comp")["dst_comp"].nunique()
            cols["n_in_events"] = nl2.groupby("dst_comp").size()
            cols["n_in_fail"] = (nl2["outcome"] == fail).groupby(nl2["dst_comp"]).sum()
            cols["n_distinct_src"] = nl2.groupby("dst_comp")["src_comp"].nunique()
            touch = pd.concat([pd.DataFrame({"c": a[cc].values, "u": a[uu].values})
                               for cc in ("src_comp", "dst_comp") for uu in ("src_userdom", "dst_userdom")])
            cols["n_distinct_users"] = touch.drop_duplicates().groupby("c").size()
            cols["node_prior_hours"] = pd.Series({c: nprior.get(c, 0) for c in auth_comps})
            nd = pd.DataFrame(index=pd.Index(auth_comps))
            for name in nn:
                nd[name] = cols[name].reindex(nd.index).fillna(0).astype(np.float64)
            node_x[[pos[c] for c in auth_comps]] = nd[nn].to_numpy().astype(np.float32)

        # ---- proc / dns
        proc = self._seq_block(p, "comp", S.raw["proc"]["sequence"]["length"], "proc", pos)
        dns = self._seq_block(d, "src_comp", S.raw["dns"]["sequence"]["length"], "dns", pos)

        # ---- flows
        fl = self._flows(f, pos)

        masks = np.zeros((len(hosts), 4), bool)
        for c in auth_comps:
            masks[pos[c], 0] = True
        for j, key in ((1, "proc_host"), (2, "flow_host"), (3, "dns_host")):
            blk = proc if j == 1 else (fl if j == 2 else dns)
            masks[blk[key], j] = True
        day = h // 24
        part = next((i for i, k in enumerate(["train", "val", "test_T1", "test_T2", "quiet"])
                     if self.parts[k]["start_hour"] <= h < self.parts[k]["end_hour"]), -1)
        tfv = {"hour_of_day": h % 24, "day_of_week": day % 7, "is_low_volume_day": 1 if day % 7 in (3, 4) else 0}
        out = {"meta": np.array([h, day, part], np.int64),
               "time_features": np.array([tfv[n] for n in S.names("time")], np.float32),
               "source_available": np.array([len(x) > 0 for x in (a, p, f, d)], bool),
               "host_comp_ids": np.array(hosts, np.int32), "node_x": node_x, "host_masks": masks,
               "edge_index": edge_index, "edge_attr": edge_attr}
        out.update(proc)
        out.update(dns)
        out.update(fl)
        return out

    def _seq_block(self, df, comp_col, L, kind, pos):
        names = self.spec.names(f"{kind}_scalars")
        hosts, offs, toks, se, uc, scal = [], [0], [], [], [], []
        tokmap = self.proc_tok if kind == "proc" else self.dns_tok
        idcol = "proc_id" if kind == "proc" else "resolved_comp"
        if len(df):
            for c, g in df.groupby(comp_col, sort=True):             # groupby keeps original (chronological) order
                n = len(g)
                keep = list(range(n)) if n <= L else [math.floor(k * (n - 1) / (L - 1) + 0.5) for k in range(L)]
                gk = g.iloc[keep]
                t = [tokmap.get(x, 1) for x in g[idcol]]
                hosts.append(pos[c]); offs.append(offs[-1] + len(gk))
                toks += [tokmap.get(x, 1) for x in gk[idcol]]
                if kind == "proc":
                    se += gk["start_end"].tolist(); uc += gk["user_cat"].tolist()
                vals = {"n_events": n, "n_lookups": n, "n_unique_procs": g[idcol].nunique() if kind == "proc" else None,
                        "n_unique": g[idcol].nunique(), "n_unk": sum(1 for x in t if x == 1),
                        "n_distinct_users": g["userdom"].nunique() if kind == "proc" else None,
                        "was_truncated": 1 if n > L else 0}
                scal.append([vals[k] for k in names])
        out = {f"{kind}_host": np.array(hosts, np.int32), f"{kind}_offsets": np.array(offs, np.int64),
               f"{kind}_tokens": np.array(toks, np.int16), f"{kind}_scalars": np.array(scal, np.float32).reshape(-1, len(names))}
        if kind == "proc":
            out["proc_start_end"] = np.array(se, np.int16)
            out["proc_user_cat"] = np.array(uc, np.int16)
        return out

    def _flows(self, f, pos):
        names, snames = self.spec.names("flows_bin"), self.spec.names("flows_scalars")
        if not len(f):
            return {"flow_host": np.zeros(0, np.int32), "flow_minute_host": np.zeros(0, np.int32),
                    "flow_minute": np.zeros(0, np.int8), "flow_minute_x": np.zeros((0, len(names)), np.float32),
                    "flow_scalars": np.zeros((0, len(snames)), np.float32)}
        P = self.enums["protocol"]
        proto_name = {P.get("6"): "tcp", P.get("17"): "udp", P.get("1"): "icmp"}
        f = f.assign(minute=(f["time"] % 3600) // 60, _one=1,
                     _anon=f["dst_port_id"].map(self.anon).astype(np.int64),
                     _bucket=f["dst_port_id"].map(self.bucket),
                     _proto=f["protocol"].map(lambda x: proto_name.get(x, "other")))
        for bi, b in enumerate(self.buckets):
            f[f"_b{bi}"] = (f["_bucket"] == bi).astype(np.int64)
        for p in ("tcp", "udp", "icmp", "other"):
            f[f"_p_{p}"] = (f["_proto"] == p).astype(np.int64)
        go = f.groupby(["src_comp", "minute"])
        out = pd.DataFrame({"out_n_flows": go["_one"].sum(), "out_bytes": go["bytes"].sum(), "out_packets": go["packets"].sum(),
                            "out_n_distinct_dst": go["dst_comp"].nunique(), "out_n_anon_dstport": go["_anon"].sum(),
                            "out_duration_sum": go["duration"].sum()})
        for bi, b in enumerate(self.buckets):
            out[f"out_bucket_{b}"] = go[f"_b{bi}"].sum()
        for p in ("tcp", "udp", "icmp", "other"):
            out[f"_o_{p}"] = go[f"_p_{p}"].sum()
        out.index.names = ["c", "minute"]
        gi = f.groupby(["dst_comp", "minute"])
        inn = pd.DataFrame({"in_n_flows": gi["_one"].sum(), "in_bytes": gi["bytes"].sum(), "in_packets": gi["packets"].sum(),
                            "in_n_distinct_src": gi["src_comp"].nunique()})
        for p in ("tcp", "udp", "icmp", "other"):
            inn[f"_i_{p}"] = gi[f"_p_{p}"].sum()
        inn.index.names = ["c", "minute"]
        m = out.join(inn, how="outer").fillna(0).sort_index()
        for p in ("tcp", "udp", "icmp", "other"):
            m[f"proto_{p}"] = m[f"_o_{p}"] + m[f"_i_{p}"]
        m = m.reset_index()
        host_ids = sorted(m["c"].unique())
        fidx = {c: i for i, c in enumerate(host_ids)}
        sc = m.groupby("c").agg(total_flows_out=("out_n_flows", "sum"), total_flows_in=("in_n_flows", "sum"),
                                active_minutes=("minute", "size")).reindex(host_ids)
        return {"flow_host": np.array([pos[c] for c in host_ids], np.int32),
                "flow_minute_host": np.array([fidx[c] for c in m["c"]], np.int32),
                "flow_minute": m["minute"].to_numpy().astype(np.int8),
                "flow_minute_x": m[names].to_numpy(np.float64).astype(np.float32),
                "flow_scalars": sc[snames].to_numpy(np.float64).astype(np.float32)}
