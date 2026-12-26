import json

import pytest

from common import config, ollama_client
from task1_maintenance_agent import database
from task1_maintenance_agent.agent import process_complaint


def fake_llm(monkeypatch, *replies):
    """Pretend to be Ollama, returning the given replies in order."""
    queue = list(replies)
    monkeypatch.setattr(config, "MODE", "ollama")
    monkeypatch.setattr(ollama_client, "chat_json", lambda messages, schema: queue.pop(0))


def reply(category="Mechanical", priority="Low"):
    return json.dumps({"category": category, "priority": priority, "reason": "Test reason."})


def test_valid_reply_is_stored(monkeypatch):
    fake_llm(monkeypatch, reply())
    result = process_complaint("The belt is frayed.")
    assert result.id == 1 and result.category.value == "Mechanical"
    assert database.history()[0]["complaint"] == "The belt is frayed."


def test_invalid_reply_is_retried(monkeypatch):
    fake_llm(monkeypatch, reply(category="Plumbing"), reply(category="Sensor"))
    assert process_complaint("Gauge is stuck.").category.value == "Sensor"


def test_two_invalid_replies_are_flagged(monkeypatch):
    fake_llm(monkeypatch, "not json", "{}")
    result = process_complaint("Gauge is stuck.")
    assert result.category.value == "Unknown" and result.needs_review


def test_hazard_overrides_model_priority(monkeypatch):
    fake_llm(monkeypatch, reply("Electrical", "Low"))
    assert process_complaint("Smoke from the panel.").priority.value == "High"


def test_unreachable_llm_stores_nothing(monkeypatch):
    monkeypatch.setattr(config, "MODE", "ollama")
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:1")
    with pytest.raises(ollama_client.LLMUnavailableError):
        process_complaint("Pump leaking.")
    assert database.history() == []


@pytest.mark.parametrize("text", ["", "   ", "x" * 2001])
def test_bad_input_is_rejected(text):
    with pytest.raises(ValueError):
        process_complaint(text)
