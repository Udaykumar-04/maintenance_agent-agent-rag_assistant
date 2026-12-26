import os
import requests
from common import config

class LLMUnavailableError(RuntimeError):
    """Ollama is not running, the model is missing, or the reply was unusable."""

def post(path: str, payload: dict) -> dict:
    try:
        response = requests.post(f"{config.OLLAMA_URL}{path}", json=payload, timeout=180)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise LLMUnavailableError(
            f"Ollama request to {path} failed: {exc}. Check that Ollama is running and that "
            f"you pulled '{config.LLM_MODEL}' and '{config.EMBED_MODEL}', or set APP_MODE=offline."
        ) from exc

def chat_json(messages: list[dict], schema: dict) -> str:
    if config.MODE == "cloud":
        from groq import Groq
        client = Groq(api_key=config.GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        return resp.choices[0].message.content

    data = post("/api/chat", {
        "model": config.LLM_MODEL,
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0},
    })
    return data["message"]["content"]