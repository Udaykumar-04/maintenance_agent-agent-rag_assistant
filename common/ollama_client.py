"""Minimal client for the two Ollama REST endpoints this project uses."""
import requests

from common import config


class LLMUnavailableError(RuntimeError):
    """Ollama is not running, the model is missing, or the reply was unusable."""


def _post(path: str, payload: dict) -> dict:
    try:
        response = requests.post(f"{config.OLLAMA_URL}{path}", json=payload, timeout=180)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise LLMUnavailableError(
            f"Ollama request to {path} failed: {exc}. Check that Ollama is running and that "
            f"you pulled '{config.LLM_MODEL}' and '{config.EMBED_MODEL}', "
            "or set APP_MODE=offline."
        ) from exc


def chat_json(messages: list[dict], schema: dict) -> str:
    """Ask the LLM for a reply constrained to `schema`; returns the raw JSON text."""
    data = _post("/api/chat", {
        "model": config.LLM_MODEL,
        "messages": messages,
        "format": schema,
        "stream": False,
        "options": {"temperature": 0},  # repeatable classification
    })
    try:
        return data["message"]["content"]
    except (KeyError, TypeError) as exc:
        raise LLMUnavailableError(f"Unexpected Ollama reply: {data}") from exc


def embed(texts: list[str]) -> list[list[float]]:
    data = _post("/api/embed", {"model": config.EMBED_MODEL, "input": texts})
    vectors = data.get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise LLMUnavailableError("Ollama returned an unexpected number of embeddings.")
    return vectors
