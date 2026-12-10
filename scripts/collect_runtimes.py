"""Collect the measured runtime of every pipeline step on the FULL data from the artifacts each step recorded.
Writes reports/prep/pipeline_runtimes_full.json (used by README.md and the D2 notebook)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))  # noqa: E731


def main():
    r = {}
    r["to_parquet"] = sum(J(f"data/parquet/{s}/_SUCCESS.json")["elapsed_sec"] for s in ("auth", "proc", "flows", "dns", "redteam"))
    r["audit"] = sum(J("reports/audit/audit_timing.json").values())
    r["build_mappings"] = J("data/mappings/mapping_stats.json")["elapsed_sec"]
    r["encode"] = sum(J(f"data/clean/{s}/_SUCCESS.json")["elapsed_sec"] for s in ("auth", "proc", "flows", "dns", "redteam"))
    r["verify_clean"] = J("reports/prep/clean_stats.json")["verify_elapsed_sec"]
    r["fit_vocab"] = J("data/vocab/vocab_meta.json")["elapsed_sec"]
    r["drift_report"] = J("reports/prep/drift_meta.json")["elapsed_sec"]
    r["build_windows"] = sum(J(f"data/windows/days/day_{d:02d}.json")["elapsed_sec"] for d in range(37))
    r["verify_windows"] = J("reports/prep/verify_windows.json")["elapsed_sec"]
    r["fit_norm"] = J("data/vocab/norm_stats.json")["elapsed_sec"]
    r["edge_history"] = J("data/windows/edge_first_seen_meta.json")["elapsed_sec"]
    r["build_labels"] = J("data/labels/labels_meta.json")["elapsed_sec"]
    r["check_dataset"] = J("reports/prep/check_dataset.json")["elapsed_sec"]
    r["baselines"] = J("data/scores/random/meta.json")["elapsed_sec_all_methods"]
    r["evaluate"] = J("reports/results/evaluate_meta.json")["elapsed_sec"]
    out = {"seconds": {k: round(v, 1) for k, v in r.items()}, "total_minutes": round(sum(r.values()) / 60, 1),
           "machine": "12 logical cores, 11.8 GB RAM, CPU only (reports/env.json)",
           "not_included": "verify_parquet, make_splits, report_rules, config generators, verify_labels (each < 10 s)"}
    (ROOT / "reports" / "prep" / "pipeline_runtimes_full.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
