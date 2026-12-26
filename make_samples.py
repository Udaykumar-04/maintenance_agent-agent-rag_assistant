"""Regenerate sample_outputs/ from the current mode.  python make_samples.py"""
import json
import tempfile
from pathlib import Path

from common import config
from task1_maintenance_agent.agent import process_complaint
from task4_rag_assistant.rag_pipeline import RagAssistant

COMPLAINTS = [
    "The conveyor belt motor is making unusual noises and vibrating excessively. "
    "Production has stopped.",
    "Temperature sensor reading on tank 2 keeps jumping up and down.",
    "Smoke is coming from the electrical control panel.",
    "Slight noise from the fan bearing, please check during routine service.",
    "Machine 4 is acting strange.",
]
QUESTIONS = [
    "What are the possible causes of excessive motor vibration?",
    "Why does my circuit breaker keep tripping?",
    "What is the capital of France?",
]


def main() -> None:
    out = config.ROOT / "sample_outputs"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / "samples.db"
        task1 = [process_complaint(c, db_path=db).model_dump(mode="json") for c in COMPLAINTS]
    assistant = RagAssistant()
    task4 = [assistant.ask(q) for q in QUESTIONS]
    for name, data in (("task1_examples.json", task1), ("task4_examples.json", task4)):
        (out / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote samples to {out} (mode={config.MODE})")


if __name__ == "__main__":
    main()
