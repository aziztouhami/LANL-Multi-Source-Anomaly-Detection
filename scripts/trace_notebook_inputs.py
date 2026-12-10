"""Record which files under reports/ the four notebooks actually read -> reports/notebook_inputs.txt.

Each notebook is executed (not saved) with an extra first cell that installs a Python audit hook on file opens.
The resulting list is what the submission zip ships in code/reports/.

    python scripts/trace_notebook_inputs.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["D2_Dataset_and_Preprocessing", "01_data_audit", "02_preprocessing", "03_baselines"]


def main() -> int:
    log = Path(tempfile.mkdtemp()) / "opened.txt"
    hook = f'''
import sys, functools
import polars as _pl
_LOG = open(r"{log}", "a", encoding="utf-8")
def _note(x):
    try:
        _LOG.write(str(x) + "\\n"); _LOG.flush()
    except Exception:
        pass
def _audit(event, args):
    if event == "open" and args:
        _note(args[0])
sys.addaudithook(_audit)
def _wrap(fn):                      # polars reads files in Rust, outside the Python open() audit hook
    @functools.wraps(fn)
    def inner(source, *a, **k):
        for s in (source if isinstance(source, (list, tuple)) else [source]):
            _note(s)
        return fn(source, *a, **k)
    return inner
for _name in ("read_csv", "read_parquet", "scan_parquet", "scan_csv", "read_json", "read_ndjson"):
    setattr(_pl, _name, _wrap(getattr(_pl, _name)))
'''
    for name in NOTEBOOKS:
        nb = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
        nb.cells.insert(0, nbformat.v4.new_code_cell(hook))
        NotebookClient(nb, timeout=1800, kernel_name="lanl-anomaly",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        print("traced", name, flush=True)
    reports = (ROOT / "reports").resolve()
    found = set()
    for line in log.read_text(encoding="utf-8").splitlines():
        p = Path(line)
        if not p.is_absolute():
            p = (ROOT / p)
        try:
            rel = p.resolve().relative_to(reports)
        except (ValueError, OSError):
            continue
        if (reports / rel).is_file():
            found.add(f"reports/{rel.as_posix()}")
    out = ROOT / "reports" / "notebook_inputs.txt"
    out.write_text("\n".join(sorted(found)) + "\n", encoding="utf-8")
    print(f"{len(found)} files under reports/ are read by the notebooks -> {out.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
