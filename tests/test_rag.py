import json

from common import config, ollama_client
from task4_rag_assistant.rag_pipeline import NO_ANSWER, RagAssistant


def use_fake_llm(monkeypatch, assistant, **reply):
    """The index stays offline; only retrieval results and generation are faked."""
    chunks = assistant.store.search("motor vibration")
    monkeypatch.setattr(assistant.store, "search", lambda q: chunks)
    monkeypatch.setattr(config, "MODE", "ollama")
    monkeypatch.setattr(ollama_client, "chat_json", lambda m, s: json.dumps(reply))


def test_unrelated_question_is_refused():
    result = RagAssistant().ask("What is the capital of France?")
    assert result["answer"] == NO_ANSWER and not result["grounded"]


def test_cited_answer_is_accepted(monkeypatch):
    assistant = RagAssistant()
    use_fake_llm(monkeypatch, assistant, answerable=True, answer="Loose bolts.", citations=[1])
    result = assistant.ask("motor vibration")
    assert result["answer"] == "Loose bolts." and len(result["sources"]) == 1


def test_answer_with_invented_citation_is_refused(monkeypatch):
    assistant = RagAssistant()
    use_fake_llm(monkeypatch, assistant, answerable=True, answer="Guess.", citations=[99])
    assert assistant.ask("motor vibration")["answer"] == NO_ANSWER
