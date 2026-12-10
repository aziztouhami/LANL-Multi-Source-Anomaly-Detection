"""Labels must be impossible to use in training by accident.

Fails if any Python file under src/data, src/train or src/models imports src.eval.labels (in any form) or refers to
the data/labels folder. Training/model code must also never read the raw red-team source.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARDED = [ROOT / "src" / d for d in ("data", "train", "models")]
LABEL_PATTERNS = [
    r"src\.eval\.labels", r"from\s+src\.eval\s+import\s+.*\blabels\b", r"from\s+\.+eval\s+import\s+.*\blabels\b",
    r"import\s+src\.eval\b", r"eval\.labels", r"data[/\\]+labels", r"[\"']data[\"']\s*[,/]\s*[\"']labels[\"']",
    r"/\s*[\"']labels[\"']", r"labels_meta\.json", r"edge_hour_labels", r"host_hour_labels", r"redteam_events\.parquet",
]
REDTEAM_PATTERNS = [r"redteam", r"red_team"]


def py_files(dirs):
    for d in dirs:
        if d.exists():
            yield from sorted(d.rglob("*.py"))


@pytest.mark.parametrize("path", list(py_files(GUARDED)), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_label_access(path):
    text = path.read_text(encoding="utf-8")
    hits = [p for p in LABEL_PATTERNS if re.search(p, text)]
    assert not hits, f"{path.relative_to(ROOT)} touches the evaluation labels: {hits}"


@pytest.mark.parametrize("path", list(py_files([ROOT / "src" / "train", ROOT / "src" / "models"])) or [None])
def test_training_code_never_reads_redteam(path):
    if path is None:
        pytest.skip("no training/model code yet")
    text = path.read_text(encoding="utf-8").lower()
    assert not any(re.search(p, text) for p in REDTEAM_PATTERNS), f"{path} refers to red-team data"


def test_guard_detects_violation(tmp_path):
    """The patterns really catch the usual ways of loading labels."""
    bad = ["from src.eval import labels", "import src.eval.labels as L", "from src.eval.labels import events",
           "p = ROOT / 'data' / 'labels' / 'x.parquet'", "pl.read_parquet('data/labels/edge_hour_labels.parquet')"]
    for line in bad:
        assert any(re.search(p, line) for p in LABEL_PATTERNS), line
