"""Optional local settings from a gitignored `.env` file in the repo root.

Only entry points call this (the agent CLI, the console, the live-run script), never
library code, and values already in the environment always win. Values are never
printed. The default path is looked up at call time, so tests can point it elsewhere.
"""

from __future__ import annotations

import os
import pathlib

DEFAULT_ENV_PATH = pathlib.Path(__file__).resolve().parents[1] / ".env"


def load_dotenv(path: str | os.PathLike | None = None) -> list[str]:
    """Load KEY=VALUE lines into os.environ (existing values win). Returns key names."""
    path = pathlib.Path(path) if path is not None else DEFAULT_ENV_PATH
    loaded = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value
                    loaded.append(key)
    return loaded
