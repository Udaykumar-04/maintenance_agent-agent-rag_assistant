"""Deterministic rules: a safety net for the LLM, and the offline stand-in."""
import re

from task1_maintenance_agent.schemas import Category, Classification, Priority

# Any of these forces High priority, whatever the model says. Negations such as
# "no smoke" also match: over-escalating is safer than missing a hazard.
HAZARD_PATTERN = re.compile(
    r"\b(smoke|smoking|fire|flames?|spark(s|ing)?|burning|electric(al)? shock|"
    r"explosion|gas leak|injur(y|ed)|production (has )?(stopped|halted)|line is down)\b",
    re.IGNORECASE,
)

KEYWORDS = {
    Category.SENSOR: ["sensor", "reading", "transmitter", "thermocouple", "probe",
                      "calibration", "encoder", "proximity", "gauge", "signal"],
    Category.ELECTRICAL: ["breaker", "fuse", "wiring", "wire", "cable", "voltage", "power",
                          "panel", "short circuit", "spark", "winding", "tripp"],
    Category.MECHANICAL: ["bearing", "belt", "gear", "shaft", "vibrat", "noise", "leak",
                          "seal", "lubric", "grinding", "jam", "coupling", "misalign"],
}


def find_hazard(text: str) -> str | None:
    match = HAZARD_PATTERN.search(text)
    return match.group(0) if match else None


def keyword_classify(complaint: str) -> Classification:
    """Offline mode only. Counts keyword hits; it does not understand language."""
    text = complaint.lower()
    scores = {
        category: sum(bool(re.search(rf"\b{re.escape(word)}", text)) for word in words)
        for category, words in KEYWORDS.items()
    }
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return Classification(category=Category.UNKNOWN, priority=Priority.MEDIUM,
                              reason="No known equipment keywords were found.")
    low = re.search(r"\b(minor|slight|cosmetic|routine|scheduled)\b", text)
    return Classification(
        category=best,
        priority=Priority.LOW if low else Priority.MEDIUM,
        reason=f"Offline keyword rules matched {best.value.lower()} terms.",
    )
