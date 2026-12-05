"""Project configuration, in the style of token-cost-equity: a ``.env`` file with ``PROJECT_ROOT``.

``.env`` (git-ignored; copy ``.env.example``)::

    PROJECT_ROOT=/path/to/equity     # optional: defaults to the repository root
    HF_TOKEN=hf_...                  # Hugging Face read token for the gated fgeval dataset

python-dotenv is used when installed; otherwise a plain ``KEY=VALUE`` parser reads the file.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_env(path: str | Path | None = None) -> None:
    """Load ``.env`` into ``os.environ`` without overriding variables that are already set."""
    path = Path(path) if path else REPO_ROOT / ".env"
    try:
        from dotenv import load_dotenv
        load_dotenv(path)
        return
    except ImportError:
        pass
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.split(" #")[0].strip().strip("'\""))


def project_root() -> Path:
    """``PROJECT_ROOT`` from the environment or ``.env``; the repository root by default."""
    load_env()
    return Path(os.environ.get("PROJECT_ROOT") or REPO_ROOT).expanduser().resolve()
