"""3.7 Run the whole Step-3 audit (3.1 -> 3.6) and write reports/audit/audit_findings.md.

Each script skips itself if its outputs exist (use --force to recompute everything,
or --only <name> ... to run a subset). Timings go to reports/audit/audit_timing.json.

    python src/data/audit/run_audit.py
    python src/data/audit/run_audit.py --force
    python src/data/audit/run_audit.py --findings-only
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import AUDIT_DIR, load_json, save_json  # noqa: E402

STEPS = ["coverage", "entities", "categorical", "window_stats", "redteam", "split_candidates"]
TIMING = AUDIT_DIR / "audit_timing.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="+", choices=STEPS)
    ap.add_argument("--findings-only", action="store_true")
    args = ap.parse_args()

    timing = load_json(TIMING) if TIMING.exists() else {}
    if not args.findings_only:
        for name in args.only or STEPS:
            mod = importlib.import_module(f"src.data.audit.{name}")
            print(f"\n===== {name} =====", flush=True)
            t0 = time.time()
            mod.main(args.force)
            el = time.time() - t0
            print(f"===== {name}: {el:.1f}s", flush=True)
            if el > 1.0 or name not in timing:   # keep the real compute time when a step was skipped
                timing[name] = round(el, 1)
        save_json(timing, TIMING)

    from src.data.audit.findings import write_findings
    path = write_findings(timing)
    print(f"\nTimings (s): {timing}\nFindings written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
