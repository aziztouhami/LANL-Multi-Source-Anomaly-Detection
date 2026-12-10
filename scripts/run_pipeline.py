"""Run the whole pipeline (steps 2 -> 9) in order with one command.

    python scripts/run_pipeline.py                     # full data; every step skips if its output exists
    python scripts/run_pipeline.py --force             # redo every step
    python scripts/run_pipeline.py --debug-days 2      # whole chain on the first 2 days into *_debug folders
    python scripts/run_pipeline.py --from fit_vocab    # start at a given step (earlier steps must be done)

Each step is a separate process (so memory is released between steps). A step is skipped when its output marker
exists, unless --force. Timings are written to reports/prep[_debug]/pipeline_run.json.
Step 1 (downloading the raw files) is manual: see README.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def steps(S: str) -> list[dict]:
    """(name, script, args, output marker relative to ROOT, accepts --force)."""
    c = f"configs{S}"
    return [
        {"name": "to_parquet", "script": "src/data/to_parquet.py", "out": f"data/parquet{S}/auth/_SUCCESS.json", "force": True},
        {"name": "verify_parquet", "script": "src/data/verify_parquet.py", "out": f"reports/audit{S}/verify_parquet.txt"},
        {"name": "audit", "script": "src/data/audit/run_audit.py", "out": f"reports/audit{S}/audit_findings.md", "force": True},
        {"name": "make_splits", "script": "src/data/make_splits.py", "out": f"{c}/splits.yaml"},
        {"name": "build_mappings", "script": "src/data/build_mappings.py", "out": f"data/mappings{S}/mapping_stats.json", "force": True},
        {"name": "encode", "script": "src/data/encode.py", "out": f"data/clean{S}/auth/_SUCCESS.json", "force": True},
        {"name": "verify_clean", "script": "src/data/verify_clean.py", "out": f"reports/prep{S}/verify_clean.txt"},
        {"name": "report_rules", "script": "src/data/report_rules.py", "out": f"reports/prep{S}/cleaning_rules.csv"},
        {"name": "fit_vocab", "script": "src/data/fit_vocab.py", "out": f"data/vocab{S}/vocab_meta.json", "force": True},
        {"name": "features_config", "script": "src/data/make_features_config.py", "out": f"{c}/features.yaml"},
        {"name": "drift_report", "script": "src/data/drift_report.py", "out": f"reports/prep{S}/drift_daily.csv", "force": True},
        {"name": "build_windows", "script": "src/data/build_windows.py", "out": f"data/windows{S}/index.parquet", "force": True},
        {"name": "verify_windows", "script": "src/data/verify_windows.py", "out": f"reports/prep{S}/verify_windows.txt"},
        {"name": "fit_norm", "script": "src/data/fit_norm.py", "out": f"data/vocab{S}/norm_stats.json", "force": True},
        {"name": "edge_history", "script": "src/data/edge_history.py", "out": f"data/windows{S}/edge_first_seen.parquet", "force": True},
        {"name": "build_labels", "script": "src/eval/build_labels.py", "out": f"data/labels{S}/labels_meta.json", "force": True},
        {"name": "eval_config", "script": "src/eval/make_eval_config.py", "out": f"{c}/eval.yaml"},
        {"name": "dataset_config", "script": "src/data/make_dataset_config.py", "out": f"{c}/dataset.yaml"},
        {"name": "verify_labels", "script": "src/eval/verify_labels.py", "out": f"reports/prep{S}/verify_labels.txt"},
        {"name": "check_dataset", "script": "src/data/check_dataset.py", "out": f"reports/prep{S}/check_dataset.txt",
         "debug_args": ["--workers", "0"]},
        {"name": "baselines", "script": "src/eval/baselines.py", "out": f"data/scores{S}/src_fanout/meta.json", "force": True},
        {"name": "evaluate", "script": "src/eval/evaluate.py", "out": f"reports/results{S}/baselines.csv", "force": True},
        {"name": "report_summaries", "script": "scripts/export_report_summaries.py", "out": f"reports/prep{S}/host_availability_by_part.csv"},
    ]


DEBUG_DIRS = ["configs_debug", "data/parquet_debug", "data/clean_debug", "data/mappings_debug", "data/vocab_debug",
              "data/windows_debug", "data/labels_debug", "data/scores_debug", "data/audit_cache_debug",
              "reports/audit_debug", "reports/prep_debug", "reports/results_debug", "reports/figures/audit_debug",
              "reports/figures/prep_debug", "reports/figures/results_debug"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--debug-days", type=int, default=0)
    ap.add_argument("--fresh-debug", action="store_true", help="delete all *_debug outputs first (debug from scratch)")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", nargs="+", default=None)
    args = ap.parse_args()
    S = "_debug" if args.debug_days else ""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    env.pop("PREP_DEBUG_DAYS", None)
    env.pop("AUDIT_DEBUG_DAYS", None)
    if args.debug_days:
        env["LANL_DEBUG_DAYS"] = str(args.debug_days)
        if args.fresh_debug:
            for d in DEBUG_DIRS:
                shutil.rmtree(ROOT / d, ignore_errors=True)
    else:
        env.pop("LANL_DEBUG_DAYS", None)
    todo = steps(S)
    names = [s["name"] for s in todo]
    if args.start:
        todo = todo[names.index(args.start):]
    if args.only:
        todo = [s for s in todo if s["name"] in args.only]
    log_dir = ROOT / f"reports/prep{S}"
    log_dir.mkdir(parents=True, exist_ok=True)
    run = {"debug_days": args.debug_days, "force": args.force, "steps": []}
    t_all = time.time()
    for st in todo:
        out = ROOT / st["out"]
        if out.exists() and not args.force:
            print(f"[skip] {st['name']:<16} ({st['out']} exists)", flush=True)
            run["steps"].append({"step": st["name"], "status": "skipped"})
            continue
        cmd = [PY, st["script"]] + (["--force"] if args.force and st.get("force") else []) \
            + (st.get("debug_args", []) if args.debug_days else [])
        print(f"[run ] {st['name']:<16} {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        with open(log_dir / f"pipeline_{st['name']}.log", "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        el = round(time.time() - t0, 1)
        run["steps"].append({"step": st["name"], "status": "ok" if rc == 0 else f"FAILED rc={rc}", "seconds": el})
        print(f"       {st['name']:<16} {'ok' if rc == 0 else 'FAILED'} in {el}s", flush=True)
        if rc != 0:
            print(f"see {log_dir / ('pipeline_' + st['name'] + '.log')}")
            break
    run["total_seconds"] = round(time.time() - t_all, 1)
    (log_dir / "pipeline_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    ok = all(s["status"] in ("ok", "skipped") for s in run["steps"])
    print(f"{'DONE' if ok else 'STOPPED'} in {run['total_seconds']}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
