"""The server is started from backend/ or the repo root; data paths must not depend on that."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def relative_data_dir(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "data")
    monkeypatch.delenv("CHROMA_DIR", raising=False)
    monkeypatch.delenv("UPLOAD_DIR", raising=False)


@pytest.mark.parametrize("start_dir", [REPO_ROOT, REPO_ROOT / "backend"])
def test_relative_data_dir_resolves_to_repo_root(relative_data_dir, monkeypatch, start_dir):
    monkeypatch.chdir(start_dir)
    settings = Settings()
    assert Path(settings.resolved_data_dir()) == REPO_ROOT / "data"
    assert Path(settings.resolved_chroma_dir()) == REPO_ROOT / "data" / "chroma"
    assert Path(settings.resolved_upload_dir()) == REPO_ROOT / "data" / "uploads"


def test_absolute_data_dir_is_untouched(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.delenv("CHROMA_DIR", raising=False)
    settings = Settings()
    assert Path(settings.resolved_data_dir()) == tmp_path / "elsewhere"
    assert Path(settings.resolved_chroma_dir()) == tmp_path / "elsewhere" / "chroma"


def test_session_manifests_follow_resolved_data_dir(relative_data_dir, monkeypatch):
    from backend import session_store
    from backend.config import get_settings

    monkeypatch.chdir(REPO_ROOT / "backend")
    get_settings.cache_clear()
    path = session_store.manifest_path("00000000-0000-4000-8000-000000000000")
    assert REPO_ROOT / "data" / "sessions" in Path(path).parents
