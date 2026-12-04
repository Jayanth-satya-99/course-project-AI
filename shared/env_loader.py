"""
Zero-dependency `.env` loader (`shared/env_loader.py`).
Automatically loads `<repo_root>/.env` into `os.environ` (without overwriting
already-exported shell variables unless `override=True`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional


DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env(env_path: Optional[str | Path] = None, override: bool = False) -> Dict[str, str]:
    path = Path(env_path) if env_path else DEFAULT_ENV_PATH
    loaded: Dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if (len(val) >= 2) and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        loaded[key] = val
        if override or key not in os.environ:
            os.environ[key] = val
    return loaded
