"""Runtime settings. Model names and thresholds come from the environment."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Uvicorn is often started from backend/, so a relative ".env" would miss the repo root file.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ROOT_ENV = _REPO_ROOT / ".env"


def _anchor(path: str) -> str:
    """Relative data paths mean 'under the repo root', not 'under whatever cwd uvicorn started in'."""
    p = Path(path)
    return str(p if p.is_absolute() else _REPO_ROOT / p)


def _model_chain(primary: str, fallbacks: str) -> list[str]:
    ordered: list[str] = []
    for raw in (*primary.split(","), *fallbacks.split(",")):
        name = raw.strip()
        if name and name not in ordered:
            ordered.append(name)
    return ordered


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(_ROOT_ENV), env_file_encoding="utf-8", extra="ignore")

    GOOGLE_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    COHERE_API_KEY: str = ""

    LLM_MODEL: str = "gemini-3.5-flash-lite"
    LLM_FALLBACK_MODELS: str = "gemini-3.1-flash-lite,gemini-3-flash-preview"
    REWRITE_MODEL: str = "gemini-3.5-flash-lite"
    REWRITE_FALLBACK_MODELS: str = "gemini-3.1-flash-lite,gemini-3-flash-preview"
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    # Alternative for non-English Gazette text: rerank-multilingual-v3.0
    RERANK_MODEL: str = "rerank-english-v3.0"

    # Low gate: the model's refusal sentence handles traps that score high on lexical overlap.
    RERANK_MIN_SCORE: float = 0.05
    RERANK_MAX_N: int = 8
    RERANK_RELATIVE_CUTOFF: float = 0.0
    RERANK_LOG_TOP_K: int = 5

    HYBRID_K: int = 15
    BM25_WEIGHT: float = 0.3
    DENSE_WEIGHT: float = 0.7
    HISTORY_TURNS: int = 6
    MAX_OUTPUT_TOKENS: int = 1024
    REWRITE_MAX_OUTPUT_TOKENS: int = 512

    # 15s per model and 1 attempt per model; on 429/503/504/timeout we move to the next fallback model.
    LLM_TIMEOUT_S: float = 15.0
    LLM_MAX_RETRIES: int = 1
    # Gemini 3 only. Leave empty for models that do not accept thinking_level.
    LLM_THINKING_LEVEL: str = "low"

    MAX_UPLOAD_MB: int = 20
    MAX_FILES_PER_UPLOAD: int = 10
    MIN_EXTRACTED_CHARS: int = 20
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120

    DATA_DIR: str = "data"
    CHROMA_DIR: str = ""
    UPLOAD_DIR: str = ""
    FRONTEND_ORIGINS: str = "http://localhost:3000,http://localhost:5173"

    EMBED_BATCH_SIZE: int = 80
    # Backoff applies to 429 responses only. Other errors fail the batch at once.
    EMBED_MAX_RETRIES: int = 6
    EMBED_BACKOFF_BASE_S: float = 2.0
    EMBED_BACKOFF_MAX_S: float = 60.0

    REFUSAL_SENTENCE: str = "I couldn't find that in the uploaded documents."

    def llm_models(self) -> list[str]:
        return _model_chain(self.LLM_MODEL, self.LLM_FALLBACK_MODELS)

    def rewrite_models(self) -> list[str]:
        return _model_chain(self.REWRITE_MODEL, self.REWRITE_FALLBACK_MODELS)

    def resolved_data_dir(self) -> str:
        return _anchor(self.DATA_DIR)

    def resolved_chroma_dir(self) -> str:
        return _anchor(self.CHROMA_DIR) if self.CHROMA_DIR else os.path.join(self.resolved_data_dir(), "chroma")

    def resolved_upload_dir(self) -> str:
        return _anchor(self.UPLOAD_DIR) if self.UPLOAD_DIR else os.path.join(self.resolved_data_dir(), "uploads")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def check_api_keys(settings: Settings | None = None) -> bool:
    """Warn when both GOOGLE_API_KEY and GEMINI_API_KEY are set."""
    cfg = settings or get_settings()
    google_key = cfg.GOOGLE_API_KEY or os.environ.get("GOOGLE_API_KEY", "")
    gemini_key = cfg.GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY", "")
    if google_key and gemini_key:
        message = "Both GOOGLE_API_KEY and GEMINI_API_KEY are set; using GOOGLE_API_KEY."
        logger.warning(message)
        from backend.obs import emit

        emit("config_warning", level="warning", message=message)
        return True
    return False
