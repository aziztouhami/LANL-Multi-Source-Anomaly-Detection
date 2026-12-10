"""Step 9: evaluation harness implementing configs/eval.yaml.

Input: data/scores/<method>/hour_HHHH.npy, aligned with each hour's edge_index (score-mode order).
Labels are read only here (via src/eval/labels.py). Thresholds are chosen on VALIDATION scores by alert budget
(no labels), frozen, then applied to every test period and to the quiet period (alert volume only).

Units: edge-hour (main); host-hour (src role: host score = max over its outgoing edges, label = red-team source;
dst role: max over incoming edges, label = red-team destination); event (715 distinct events; detected if its
edge-hour alerts; the never-in-auth events count as MISSED, plus a variant excluding them).
Variants: all edges, and excluding every edge whose src is C17693 (robustness to the dominant source host).

Outputs: reports/results/<method>.json, reports/results/baselines.csv (long format)

    python src/eval/evaluate.py [--methods ...] [--force]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import check_split_hash, make_logger, save_json  # noqa: E402
from src.eval import labels as L  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.utils import paths as P  # noqa: E402

DOMINANT = "C17693"
EVAL_PARTS = ["test_T1", "test_T2", "test"]


class Catalog:
    """Per part: concatenated edge arrays (hour, local src idx, src comp, dst comp, edge label, edge index in hour)."""

    def __init__(self, cfg: dict):
        idx = pl.read_parquet(P.WINDOWS / "index.parquet")
        self.available = set(idx["hour"].to_list())
        self.parts = {k: v for k, v in cfg["periods"].items()}
        self.hours = {}
        for key, v in self.parts.items():
            self.hours[v["name"]] = [h for h in range(v["hours"][0], v["hours"][1]) if h in self.available]
        comps = pl.read_parquet(P.MAPPINGS / "computers.parquet")
        dom = comps.filter(pl.col("comp_name") == DOMINANT)["comp_id"]
        self.dominant = int(dom[0]) if dom.len() else -1
        self._cache: dict[str, dict] = {}

    def get(self, part: str) -> dict:
        if part in self._cache:
            return self._cache[part]
        cols = {k: [] for k in ("hour", "src_local", "src", "dst", "dst_local", "y", "host_label_src", "host_label_dst", "n_hosts")}
        for h in self.hours.get(part, []):
            with np.load(P.WINDOWS / "hours" / f"hour_{h:04d}.npz") as z:
                hosts, ei = z["host_comp_ids"], z["edge_index"]
            el, hl = L.hour_labels(h, ei.shape[1], len(hosts))
            cols["hour"].append(np.full(ei.shape[1], h, np.int32))
            cols["src_local"].append(ei[0]); cols["dst_local"].append(ei[1])
            cols["src"].append(hosts[ei[0]]); cols["dst"].append(hosts[ei[1]])
            cols["y"].append(el)
            cols["host_label_src"].append((hl & 1) > 0); cols["host_label_dst"].append((hl & 2) > 0)
            cols["n_hosts"].append(len(hosts))
        if not cols["hour"]:
            self._cache[part] = {}
            return {}
        out = {k: (np.concatenate(v) if k not in ("host_label_src", "host_label_dst", "n_hosts") else v) for k, v in cols.items()}
        sizes = [len(x) for x in cols["hour"]]
        out["offset"] = dict(zip(self.hours[part], np.r_[0, np.cumsum(sizes)[:-1]].tolist()))   # start of each hour
        self._cache[part] = out
        return out


def load_scores(method: str, hours: list[int]) -> np.ndarray:
    return np.concatenate([np.load(P.SCORES / method / f"hour_{h:04d}.npy") for h in hours]) if hours else np.zeros(0, np.float32)


def host_scores(cat: dict, s: np.ndarray, role: str) -> tuple[np.ndarray, np.ndarray]:
    """Per hour: host score = max of its outgoing (src) / incoming (dst) edge scores; only hosts with such edges."""
    loc = cat["src_local"] if role == "src" else cat["dst_local"]
    labels = cat["host_label_src"] if role == "src" else cat["host_label_dst"]
    hs, hy, start = [], [], 0
    hours = cat["hour"]
    bounds = np.r_[0, np.nonzero(np.diff(hours))[0] + 1, len(hours)]
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        n = cat["n_hosts"][i]
        m = np.full(n, -np.inf)
        np.maximum.at(m, loc[a:b], s[a:b].astype(np.float64))
        present = np.isfinite(m)
        hs.append(m[present]); hy.append(labels[i][present])
    return np.concatenate(hs), np.concatenate(hy).astype(np.int8)


def ranking_block(y, s, ks) -> dict:
    out = {"n": int(len(y)), "positives": int(y.sum()), "positive_rate": float(y.mean()) if len(y) else float("nan"),
           "pr_auc": M.average_precision(y, s), "roc_auc": M.roc_auc(y, s)}
    for k in ks:
        p, r = M.top_k(y, s, k)
        out[f"precision@{k}"], out[f"recall@{k}"] = p, r
    return out


def evaluate_method(method: str, cat: Catalog, cfg: dict, log) -> dict:
    ks = cfg["metrics"]["top_k"]["precision_at_k"]
    budgets = cfg["threshold"]["alert_budgets_per_day"]
    val_hours = cat.hours.get("val", [])
    val_s = load_scores(method, val_hours)
    n_val_days = len(val_hours) / 24
    thr = {B: M.threshold_from_budget(val_s, n_val_days, B) for B in budgets} if len(val_s) else {}
    ev_all, ehl = L.events(), L.edge_hour_labels()
    res = {"method": method, "thresholds": {str(B): {"threshold": t[0], "fraction_at_threshold": t[1]} for B, t in thr.items()},
           "val_hours": len(val_hours), "parts": {}}

    for part in EVAL_PARTS:
        c = cat.get(part)
        if not c:
            continue
        s = load_scores(method, cat.hours[part])
        days = len(cat.hours[part]) / 24
        pr = {}
        for variant, mask in (("all", np.ones(len(s), bool)), (f"excl_{DOMINANT}", c["src"] != cat.dominant)):
            y, sv = c["y"][mask].astype(np.int8), s[mask]
            blk = {"edge_hour": ranking_block(y, sv, ks)}
            blk["edge_hour"]["at_budget"] = {str(B): M.at_threshold(y, sv, t[0], t[1], days) for B, t in thr.items()}
            if variant == "all":
                for role in ("src", "dst"):
                    hsv, hy = host_scores(c, s, role)
                    blk[f"host_hour_{role}"] = ranking_block(hy, hsv, ks)
            # event unit
            hours_set = set(cat.hours[part])
            ev = ev_all.filter(pl.col("hour").is_in(list(hours_set)))
            if variant != "all":
                ev = ev.filter(pl.col("src_comp") != cat.dominant)
            ev_scores = np.full(ev.height, -np.inf)
            if ev.height:
                hour_off = c["offset"]
                ig = ev["in_window_graph"].to_numpy()
                pos = np.array([hour_off[h] + e if g else -1 for h, e, g in zip(ev["hour"].to_list(), ev["edge_idx"].to_list(), ig)])
                ev_scores[ig] = s[pos[ig]]
            blk["event"] = {"events": ev.height}
            for B, t in thr.items():
                blk["event"][str(B)] = M.event_recall(M.alert_prob(ev_scores, t[0], t[1]), ev["pair_never_in_auth"].to_numpy())
            # detection delay per source host and per pair
            eh = ehl.filter(pl.col("hour").is_in(list(hours_set)) & (pl.col("edge_idx") >= 0))
            if variant != "all":
                eh = eh.filter(pl.col("src_comp") != cat.dominant)
            if eh.height and ev.height:
                hour_off_arr = c["offset"]
                eh_s = s[[hour_off_arr[h] + e for h, e in zip(eh["hour"].to_list(), eh["edge_idx"].to_list())]]
                blk["detection_delay"] = {}
                for B, t in thr.items():
                    al = eh.with_columns(pl.Series("p", M.alert_prob(eh_s, t[0], t[1]))).filter(pl.col("p") > 0)
                    dd = {}
                    for gname, gcols in (("per_source_host", ["src_comp"]), ("per_pair", ["src_comp", "dst_comp"])):
                        first = ev.group_by(gcols).agg(pl.col("hour").min())
                        firstd = {tuple(r[:-1]): r[-1] for r in first.rows()}
                        ah = al.group_by(gcols).agg(pl.col("hour"), pl.col("p"))
                        ahd = {tuple(r[:-2]): list(zip(r[-2], r[-1])) for r in ah.rows()}
                        d = M.detection_delay(firstd, ahd)
                        d.pop("delays"); d.pop("p_detected")
                        dd[gname] = d
                    blk["detection_delay"][str(B)] = dd
            pr[variant] = blk
        res["parts"][part] = pr

    q = cat.hours.get("quiet", [])
    if q and thr:
        qs = load_scores(method, q)
        res["quiet"] = {"hours": len(q), **{str(B): {"alerts": float(M.alert_prob(qs, *t).sum()),
                                                     "alerts_per_day": float(M.alert_prob(qs, *t).sum() / (len(q) / 24))}
                                            for B, t in thr.items()}}
    vs = {str(B): float(M.alert_prob(val_s, *t).sum() / n_val_days) for B, t in thr.items()} if len(val_s) else {}
    res["val_alerts_per_day_check"] = vs
    return res


def flatten(res: dict) -> list[dict]:
    rows = []
    m = res["method"]
    for part, pv in res["parts"].items():
        for variant, blk in pv.items():
            for unit, d in blk.items():
                if unit == "event":
                    for B, e in d.items():
                        if B == "events":
                            continue
                        for k in ("recall", "recall_excl_unmatchable", "detected", "events"):
                            rows.append({"method": m, "part": part, "unit": "event", "variant": variant, "metric": f"{k}@B{B}", "value": float(e[k])})
                elif unit == "detection_delay":
                    for B, g in d.items():
                        for gname, dd in g.items():
                            for k in ("median_delay_h", "detected", "never_detected", "groups"):
                                rows.append({"method": m, "part": part, "unit": f"delay_{gname}", "variant": variant, "metric": f"{k}@B{B}", "value": float(dd[k])})
                else:
                    for k, v in d.items():
                        if k == "at_budget":
                            for B, a in v.items():
                                for kk in ("precision", "recall", "f1", "fpr", "alerts_per_day", "tp", "fp"):
                                    rows.append({"method": m, "part": part, "unit": unit, "variant": variant, "metric": f"{kk}@B{B}", "value": float(a[kk])})
                        else:
                            rows.append({"method": m, "part": part, "unit": unit, "variant": variant, "metric": k, "value": float(v)})
    for B, q in res.get("quiet", {}).items():
        if B != "hours":
            rows.append({"method": m, "part": "quiet", "unit": "edge_hour", "variant": "all", "metric": f"alerts_per_day@B{B}", "value": q["alerts_per_day"]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(P.config("eval.yaml").read_text(encoding="utf-8"))
    check_split_hash(cfg, "configs/eval.yaml")
    methods = args.methods or sorted(p.name for p in P.SCORES.iterdir() if (p / "meta.json").exists())
    P.RESULTS.mkdir(parents=True, exist_ok=True)
    log = make_logger("evaluate")
    t0 = time.time()
    cat = Catalog(cfg)
    rows = []
    for m in methods:
        out = P.RESULTS / f"{m}.json"
        if out.exists() and not args.force:
            import json
            res = json.loads(out.read_text(encoding="utf-8"))
        else:
            t1 = time.time()
            res = evaluate_method(m, cat, cfg, log)
            res["elapsed_sec"] = round(time.time() - t1, 1)
            save_json(res, out)
        rows += flatten(res)
        t1p = res["parts"].get("test_T1", {}).get("all", {}).get("edge_hour", {})
        log.info(f"{m}: T1 PR-AUC {t1p.get('pr_auc', float('nan')):.4f} ROC {t1p.get('roc_auc', float('nan')):.4f}")
    df = pl.DataFrame(rows, schema={"method": pl.String, "part": pl.String, "unit": pl.String, "variant": pl.String,
                                    "metric": pl.String, "value": pl.Float64})
    if df.height == 0:
        log.info("no evaluation period present in the windows (e.g. a short debug run): empty results table")
    df.write_csv(P.RESULTS / "baselines.csv")
    # sanity: random PR-AUC ~ positive rate
    sanity = []
    rnd = df.filter((pl.col("method") == "random") & (pl.col("unit") == "edge_hour") & (pl.col("variant") == "all"))
    for part in rnd["part"].unique().to_list():
        r = rnd.filter(pl.col("part") == part)
        get = lambda k: r.filter(pl.col("metric") == k)["value"]  # noqa: E731
        if get("pr_auc").len() and get("positives")[0] > 0:
            ap_, rate = float(get("pr_auc")[0]), float(get("positive_rate")[0])
            ok = abs(ap_ - rate) <= 3 * rate + 1e-9 and abs(float(get("roc_auc")[0]) - 0.5) < 0.1
            sanity.append({"part": part, "pr_auc": ap_, "positive_rate": rate, "roc_auc": float(get("roc_auc")[0]), "ok": ok})
            assert ok, f"random sanity failed on {part}: AP {ap_} vs rate {rate}"
    save_json({"random_sanity": sanity, "methods": methods, "elapsed_sec": round(time.time() - t0, 1)}, P.RESULTS / "evaluate_meta.json")
    log.info(f"random sanity: {sanity}")
    log.info(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
