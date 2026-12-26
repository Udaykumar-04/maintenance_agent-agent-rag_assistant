"""The agent: analyse -> validate (retry on bad output) -> apply safety rule -> store."""
import logging
from pathlib import Path

from pydantic import ValidationError

from common import config, ollama_client
from task1_maintenance_agent import database, rules
from task1_maintenance_agent.prompts import RETRY_PROMPT, SYSTEM_PROMPT
from task1_maintenance_agent.schemas import (Category, Classification, ComplaintResult,
                                             Priority)

log = logging.getLogger("maintenance_agent")
MAX_ATTEMPTS = 2
MAX_LENGTH = 2000


def _llm_classify(complaint: str) -> tuple[Classification, bool]:
    """Returns (classification, needs_review)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": complaint},
    ]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = ollama_client.chat_json(messages, Classification.model_json_schema())
        try:
            return Classification.model_validate_json(reply), False
        except ValidationError as exc:
            log.warning("Attempt %d returned invalid output: %s", attempt, exc)
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": RETRY_PROMPT.format(error=exc.errors()[0]["msg"])},
            ]
    # Never guess silently: keep the complaint, but flag it for a person.
    fallback = Classification(category=Category.UNKNOWN, priority=Priority.MEDIUM,
                              reason="The model did not return valid output.")
    return fallback, True


def process_complaint(complaint: str, db_path: Path | None = None) -> ComplaintResult:
    complaint = (complaint or "").strip()
    if not complaint:
        raise ValueError("The complaint is empty.")
    if len(complaint) > MAX_LENGTH:
        raise ValueError(f"The complaint is longer than {MAX_LENGTH} characters.")

    if config.MODE == "offline":
        decision, needs_review = rules.keyword_classify(complaint), False
        engine = "offline-rules"
    else:
        decision, needs_review = _llm_classify(complaint)
        engine = config.LLM_MODEL

    hazard = rules.find_hazard(complaint)
    if hazard and decision.priority != Priority.HIGH:
        decision = decision.model_copy(update={
            "priority": Priority.HIGH,
            "reason": f"Raised to High by safety rule ('{hazard}'). {decision.reason}"[:500],
        })

    result = ComplaintResult(
        **decision.model_dump(), complaint=complaint, engine=engine,
        needs_review=needs_review or decision.category == Category.UNKNOWN,
    )
    return database.save(result, db_path)
