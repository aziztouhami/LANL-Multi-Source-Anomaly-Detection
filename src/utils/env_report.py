"""Write reports/env.json: software and hardware versions (no personal data)."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import polars as pl
import psutil
import torch
import torch_geometric

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    cuda = torch.cuda.is_available()
    env = {
        "python": sys.version.split()[0], "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(), "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "torch": torch.__version__, "cuda_available": cuda, "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if cuda else None,
        "gpu_note": None if cuda else "no NVIDIA GPU on this machine (only Intel UHD Graphics); CPU build of PyTorch installed",
        "torch_threads": torch.get_num_threads(), "torch_geometric": torch_geometric.__version__,
        "polars": pl.__version__, "numpy": np.__version__,
    }
    p = ROOT / "reports" / "env.json"
    p.write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
