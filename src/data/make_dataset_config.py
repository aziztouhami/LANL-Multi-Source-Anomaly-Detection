"""Write configs/dataset.yaml -- the decisions the step-8 PyTorch Dataset implements.

The constant-feature list is copied from data/vocab/norm_stats.json (train-only), so the config is self-contained.
Every decision records its reason and the audit/prep evidence it is based on.

    python src/data/make_dataset_config.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import ROOT, SPLITS, VOCAB_READ_DIR, check_split_hash, load_json, split_hash  # noqa: E402


def main() -> None:
    ns = load_json(VOCAB_READ_DIR / "norm_stats.json")
    check_split_hash(ns, "norm_stats.json")
    tr, va = SPLITS["parts"]["train"], SPLITS["parts"]["val"]
    cfg = {
        "version": 1, "generated_by": "src/data/make_dataset_config.py",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split_hash": split_hash(),
        "decisions": {
            "drop_constant_features": {
                "value": True, "features": ns["constant_in_train"],
                "reason": "std = 0 on train: carries no information for fitting and would only be scaled by the 1e-6 std floor",
                "evidence": "data/vocab/norm_stats.json constant_in_train (e.g. LogOff/TGT never occur on non-self-loop edges)"},
            "clip_normalized": {
                "value": 10.0, "reason": "heavy-tailed counts can still give extreme z-scores after log1p in val/test",
                "evidence": "reports/audit (heavy tails); reports/prep/drift_* (regime changes after train)"},
            "drop_hosts_without_any_source": {
                "value": True, "reason": "hosts only present as a DNS resolution target have all-zero features and masks",
                "evidence": "data/windows/host_hour_index.parquet: ~0.7% of host-hours have no host_has_* flag"},
            "loss_hours": {
                "train": [tr["start_hour"] + 24, tr["end_hour"]], "validation": [va["start_hour"], va["end_hour"]],
                "reason": "day 0 is warm-up context only: the causal prior-hour counters start empty "
                          "(14% of day-0 edges have edge_prior_hours = 0 vs 0.1% on day 10)",
                "evidence": "notebooks/02_preprocessing.ipynb section 8 (warm-up table)"},
            "context": {
                "window_hours": 24, "reason": "temporal GRU sees the previous W hours of each host (one full daily cycle)",
                "evidence": "strong hour-of-day cycle in reports/audit coverage figures"},
            "negative_sampling": {
                "k_uniform": 5, "k_historical": 5, "seed": "fixed per epoch (base_seed + epoch)",
                "uniform": "corrupt the destination uniformly among the hour's hosts",
                "historical": "edges seen in earlier hours (causal state) but absent this hour",
                "constraints": ["never a self-loop", "never collide with an existing edge of that hour"],
                "reason": "edge scorer P(u->v) needs contrastive non-edges; historical negatives prevent the trivial "
                          "'unseen edge = negative' shortcut",
                "evidence": "reports/prep/drift_parts.csv: 5-8% of benign test events are on edges unseen in train"},
            "max_target_positives": {
                "value": None, "suggested_cpu_value": 4096,
                "rule": "train mode only: deterministic subsample (seed, epoch, t) of hour t's positives; negatives are generated "
                        "for the kept positives only but still avoid EVERY edge that exists at hour t; null = all positives",
                "reason": "~43k positives x (1 + 10 negatives) = ~470k target pairs per hour; subsampling bounds the edge-scorer "
                          "cost per step on a CPU-only machine",
                "evidence": "reports/prep/check_dataset.txt (target pairs per sample)"},
            "batch_unit": {
                "value": "one hour (all hosts of that hour); a sample is a sequence of W consecutive hours",
                "reason": "the window files are per hour and self-contained", "evidence": "data/windows/index.parquet"},
            "tensor_dtypes": {
                "flow_x": "float16", "token_ids": "int32", "float_blocks": "float32", "indices": "int64",
                "reason": "a sample holds W=24 context hours; with float32 dense flows (n_f x 60 x 27) and int64 tokens one "
                          "sample is ~1.3 GB, too large for 12 GB RAM with DataLoader workers. Flows are standardised and "
                          "clipped to +-10 before the cast (float16 keeps ~3 significant digits); nn.Embedding accepts int32",
                "evidence": "reports/prep/check_dataset.txt (memory per sample)"},
            "labels": {
                "value": "never loaded by the Dataset", "reason": "evaluation only",
                "evidence": "tests/test_no_label_leakage.py"},
        },
    }
    from src.utils import paths as _P
    path = _P.config("dataset.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# GENERATED by src/data/make_dataset_config.py -- decisions for the step-8 Dataset.\n")
        yaml.safe_dump(cfg, f, sort_keys=False, width=120, allow_unicode=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
