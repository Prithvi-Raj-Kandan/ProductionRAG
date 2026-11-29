"""Repo-relative paths for the eval harness.

Scratch indexes, uploads, and session ids go under ``data/eval/``, which is
gitignored. Committed scores stay in ``backend/evaluation_results/``.
API keys are read from the process environment or the repo-root ``.env`` only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "dataset" / "golden_v2.jsonl"
RESULTS_DIR = REPO_ROOT / "backend" / "evaluation_results"

_EMBED_CHOICES = ("cohere", "gemini")


def ensure_repo_on_path() -> None:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_env() -> None:
    """Load the repo-root .env. Existing environment variables win."""
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)


def embed_backend() -> str:
    name = (os.environ.get("EVAL_EMBED") or "cohere").strip()
    if name not in _EMBED_CHOICES:
        choices = ", ".join(_EMBED_CHOICES)
        raise SystemExit(f"EVAL_EMBED must be one of: {choices}")
    return name


def scratch_data_dir(embed: str | None = None) -> Path:
    name = embed or embed_backend()
    path = REPO_ROOT / "data" / "eval" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def result_path(env_var: str, default: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / os.environ.get(env_var, default)


def require_env(*names: str) -> str:
    """Return the first name that is set to a non-empty value. Never print the value."""
    for name in names:
        if os.environ.get(name, "").strip():
            return name
    joined = " or ".join(names)
    raise SystemExit(f"Set {joined} in the environment or in {REPO_ROOT / '.env'}.")
