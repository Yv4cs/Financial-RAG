"""Read KEY=value lines from .env (gitignored) into the environment, without overriding
variables that are already set. The Anthropic client then finds ANTHROPIC_API_KEY there."""

import os
from pathlib import Path


def load_env_file(path: Path = Path(".env")) -> None:
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
