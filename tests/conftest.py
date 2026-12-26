"""Tests run offline and write only to temporary folders; no Ollama is needed."""
import pytest

from common import config


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODE", "offline")
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.15)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
