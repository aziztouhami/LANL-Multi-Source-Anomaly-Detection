"""Step 5.2: write configs/features.yaml -- the exact, ordered feature contract that step 6 implements.

Feature names are expanded explicitly (one entry per tensor column, in order) from data/mappings/enums.json
and data/vocab/port_buckets.json. The file records the split hash of the vocab it was generated from.

    python src/data/make_features_config.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import MAP_READ_DIR as MAP_DIR, ROOT, VOCAB_DIR, check_split_hash, load_json, split_hash  # noqa: E402

L_PROC, L_DNS = 128, 32


def F(name, desc, transform="log1p"):
    return {"name": name, "transform": transform, "description": desc}


def per_code(prefix, enum, desc):
    return [F(f"{prefix}_{v}", f"{desc} = {v} (code {c})") for v, c in sorted(enum.items(), key=lambda kv: kv[1])]


def build() -> dict:
    meta = load_json(VOCAB_DIR / "vocab_meta.json")
    check_split_hash(meta, "data/vocab")
    E = load_json(MAP_DIR / "enums.json")
    buckets = load_json(VOCAB_DIR / "port_buckets.json")["buckets"]

    time_f = [F("hour_of_day", "hour % 24 (0-23)", "none"), F("day_of_week", "day % 7 (0-6; day 0 = first dataset day)", "none"),
              F("is_low_volume_day", "day % 7 in {3, 4} (weekend-like low-volume days found in the audit)", "none")]

    edge = [F("n_events", "auth events on the edge in the hour"), F("n_success", "events with outcome Success"),
            F("n_fail", "events with outcome Fail"), F("n_distinct_src_userdom", "distinct src user@domain"),
            F("n_distinct_dst_userdom", "distinct dst user@domain")]
    edge += per_code("auth_type", E["auth_type"], "events with auth_type")
    edge += per_code("logon_type", E["logon_type"], "events with logon_type")
    edge += per_code("auth_orient", E["auth_orient"], "events with auth_orient")
    edge += per_code("src_user_cat", E["user_category"], "events with src user category")
    edge += [F("first_offset_h", "(time of first event - hour start) / 3600, in [0,1)"),
             F("last_offset_h", "(time of last event - hour start) / 3600, in [0,1)"),
             F("edge_prior_hours", "number of EARLIER hours (from hour 0, strictly before this hour) in which this edge "
                                   "appeared; causal running state")]

    node = [F("n_selfloop", "self-loop auth events (src_comp == dst_comp) on this computer")]
    node += per_code("selfloop_auth_orient", E["auth_orient"], "self-loop events with auth_orient")
    node += per_code("selfloop_logon_type", E["logon_type"], "self-loop events with logon_type")
    node += [F("n_out_events", "non-self-loop auth events as source"), F("n_out_fail", "failed events as source"),
             F("n_distinct_dst", "distinct destinations as source"), F("n_in_events", "non-self-loop auth events as destination"),
             F("n_in_fail", "failed events as destination"), F("n_distinct_src", "distinct sources as destination"),
             F("n_distinct_users", "distinct user@domain (src or dst userdom) in any auth event touching this computer, incl. self-loops"),
             F("node_prior_hours", "number of EARLIER hours in which this computer was active in auth (causal)")]

    flows_bin = [F("out_n_flows", "flows with this host as src"), F("out_bytes", "bytes of out flows"),
                 F("out_packets", "packets of out flows"), F("out_n_distinct_dst", "distinct dst computers"),
                 F("out_n_anon_dstport", "out flows to an anonymised dst port"), F("out_duration_sum", "sum of out flow durations (s)"),
                 F("in_n_flows", "flows with this host as dst"), F("in_bytes", "bytes of in flows"),
                 F("in_packets", "packets of in flows"), F("in_n_distinct_src", "distinct src computers"),
                 F("proto_tcp", "flows (in+out) with protocol 6"), F("proto_udp", "flows (in+out) with protocol 17"),
                 F("proto_icmp", "flows (in+out) with protocol 1"), F("proto_other", "flows (in+out) with any other protocol")]
    flows_bin += [F(f"out_bucket_{b['bucket']}", f"out flows whose dst port is in bucket {b['bucket']} (idx {b['bucket_idx']})")
                  for b in buckets]
    flows_scalar = [F("total_flows_out", "out flows in the hour"), F("total_flows_in", "in flows in the hour"),
                    F("active_minutes", "minutes (time//60) with >= 1 in or out flow", "log1p")]

    proc_scalar = [F("n_events", "process events in the hour (before truncation)"), F("n_unique_procs", "distinct proc_id"),
                   F("n_unk", "events whose process is out of vocabulary (UNK)"), F("n_distinct_users", "distinct user@domain"),
                   F("was_truncated", "1 if n_events > L_proc", "none")]
    dns_scalar = [F("n_lookups", "lookups by this host in the hour (before truncation)"),
                  F("n_unique", "distinct resolved computers"), F("n_unk", "lookups whose target is out of vocabulary (UNK)")]
    masks = [F(f"host_has_{s}", f"this host has >= 1 {s} event in the hour", "none") for s in ("auth", "proc", "flows", "dns")]
    masks += [F(f"source_available_{s}", f"the {s} source has >= 1 event (any host) in the hour", "none")
              for s in ("auth", "proc", "flows", "dns")]

    trunc = {"rule": "deterministic uniform stride subsampling keeping order; always keeps the first and last event",
             "indices": "idx_k = (2*k*(n-1) + (L-1)) // (2*(L-1)) for k = 0..L-1 (exact integer round-half-up of k*(n-1)/(L-1)); applied only when n > L"}
    spec = {
        "version": 1,
        "generated_by": "src/data/make_features_config.py",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_hash": split_hash(),
        "vocab": {"proc_vocab_size_with_specials": meta["proc"]["vocab_size_with_specials"],
                  "dns_vocab_size_with_specials": meta["dns"]["vocab_size_with_specials"],
                  "special_tokens": meta["special_tokens"], "n_port_buckets": meta["n_port_buckets"]},
        "window": {"unit": "hour", "hour": "time // 3600", "edge_direction": "src_comp -> dst_comp"},
        "time_features": {"dim": len(time_f), "features": time_f},
        "host_set": {"definition": "per hour: all comp_ids with any event in auth, proc, flows or dns that hour "
                                   "(auth: src or dst; flows: src or dst; dns: src_comp or resolved_comp; proc: comp)"},
        "auth_graph": {
            "edges": "NON-self-loop (src_comp, dst_comp) pairs aggregated over the hour; self-loops -> node features",
            "edge_features": {"dim": len(edge), "features": edge},
            "node_features": {"dim": len(node), "features": node}},
        "proc": {"granularity": "per (comp, hour)",
                 "sequence": {"length": L_PROC, "cls_prepended": True, "positions": L_PROC + 1,
                              "channels": [{"name": "token_idx", "pad": 0, "description": "proc vocab token (PAD 0, UNK 1, CLS 2)"},
                                           {"name": "start_end", "pad": 0, "description": "start_end enum code"},
                                           {"name": "user_cat", "pad": 0, "description": "user_category enum code"}],
                              "order": "chronological (time, then original row order)", "truncation": trunc},
                 "scalars": {"dim": len(proc_scalar), "features": proc_scalar}},
        "dns": {"granularity": "per (comp as src_comp, hour)",
                "sequence": {"length": L_DNS, "cls_prepended": True, "positions": L_DNS + 1,
                             "channels": [{"name": "token_idx", "pad": 0, "description": "dns vocab token (resolved_comp)"}],
                             "order": "chronological", "truncation": trunc},
                "scalars": {"dim": len(dns_scalar), "features": dns_scalar}},
        "flows": {"granularity": "per (comp, hour); 60 one-minute bins (minute = (time % 3600) // 60)",
                  "bins": 60, "bin_features": {"dim": len(flows_bin), "features": flows_bin},
                  "scalars": {"dim": len(flows_scalar), "features": flows_scalar}},
        "masks": {"dim": len(masks), "features": masks,
                  "note": "host_has_* = host-level presence; source_available_* = global presence, separating "
                          "'host silent' from 'source missing' (flows after day 29, day 24-25 gaps)"},
        "normalisation": {"fit_on": "train windows only (hours [0,192)), in step 6",
                          "rule": "log1p on every feature with transform log1p, then (x - mean) / max(std, 1e-6) with "
                                  "train mean/std per feature; features with transform none are not log-transformed "
                                  "but are still standardised unless listed in not_normalised",
                          "std_floor": 1e-6, "stats_file": "data/vocab/norm_stats.json",
                          "not_normalised": ["sequences", "masks", "time_features"]},
    }
    return spec


def main() -> None:
    spec = build()
    from src.utils import paths as _P
    path = _P.config("features.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# GENERATED by src/data/make_features_config.py -- the feature contract for step 6.\n"
                "# Order of `features` lists = tensor column order. Do not edit by hand; edit the generator.\n")
        yaml.safe_dump(spec, f, sort_keys=False, width=120, allow_unicode=True)
    from src.data.feature_spec import FeatureSpec
    fs = FeatureSpec(path)
    print("dims:", fs.dims())


if __name__ == "__main__":
    main()
