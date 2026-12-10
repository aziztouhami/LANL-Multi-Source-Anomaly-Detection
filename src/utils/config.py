"""Config helper: loads configs/data.yaml (single source of truth for paths/schemas)."""
from __future__ import annotations

from pathlib import Path

import yaml

from src.utils import paths as P

PROJECT_ROOT = P.ROOT
DEFAULT_CONFIG = P.config("data.yaml")


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config. Relative paths under `paths:` are resolved against the project root."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: str((PROJECT_ROOT / v).resolve()) if not Path(v).is_absolute() else v
                    for k, v in cfg["paths"].items()}
    # the central path registry wins (debug runs -> *_debug folders)
    cfg["paths"].update({"raw_dir": str(P.RAW), "parquet_dir": str(P.PARQUET), "audit_dir": str(P.AUDIT_REPORTS)})
    cfg["debug_days"] = P.DEBUG_DAYS
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg
