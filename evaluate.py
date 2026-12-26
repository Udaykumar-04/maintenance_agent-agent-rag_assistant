"""Small labelled check of both modules. Run it in Ollama mode to judge the real system."""
import tempfile
from pathlib import Path

from common import config
from task1_maintenance_agent.agent import process_complaint
from task4_rag_assistant.rag_pipeline import RagAssistant

COMPLAINTS = [  # (complaint, expected category, expected priority)
    ("The main breaker keeps tripping when the compressor starts.", "Electrical", "Medium"),
    ("Sparks are coming out of the control panel.", "Electrical", "High"),
    ("The gearbox is making a grinding noise.", "Mechanical", "Medium"),
    ("Slight oil seep at the pump seal, can wait for routine service.", "Mechanical", "Low"),
    ("The temperature sensor shows 900 C while the tank is cold.", "Sensor", "Medium"),
    ("Production has stopped because the proximity switch never detects parts.", "Sensor", "High"),
    ("Something feels off with machine 4.", "Unknown", "Medium"),
    ("The motor hums but will not turn and the line is down.", "Electrical", "High"),
]
QUESTIONS = [  # (question, file that should answer it; None = must be refused)
    ("What causes excessive motor vibration?", "motor_maintenance.txt"),
    ("Why does my circuit breaker keep tripping?", "electrical_maintenance.txt"),
    ("Why does the pump sound like it has gravel in it?", "pump_maintenance.txt"),
    ("The conveyor belt is slipping, what should I check?", "conveyor_maintenance.txt"),
    ("Why are my temperature readings erratic?", "sensor_maintenance.txt"),
    ("What is the capital of France?", None),
    ("How do I recharge the refrigerant in a chiller?", None),
]


def main() -> None:
    print(f"mode={config.MODE}\n\nTask 1")
    with tempfile.TemporaryDirectory() as folder:
        hits = 0
        for text, category, priority in COMPLAINTS:
            r = process_complaint(text, db_path=Path(folder) / "eval.db")
            ok = (r.category.value, r.priority.value) == (category, priority)
            hits += ok
            print(f"  {'PASS' if ok else 'FAIL'} {r.category.value:10} {r.priority.value:6} {text}")
        print(f"  {hits}/{len(COMPLAINTS)} correct")

    print("\nTask 4")
    assistant, hits = RagAssistant(), 0
    for question, expected in QUESTIONS:
        r = assistant.ask(question)
        ok = (not r["grounded"]) if expected is None else any(
            s.startswith(expected) for s in r["sources"])
        hits += ok
        top = r["retrieved_chunks"][0]["similarity"]
        print(f"  {'PASS' if ok else 'FAIL'} top_similarity={top:<6} {question}")
    print(f"  {hits}/{len(QUESTIONS)} correct (MIN_SIMILARITY={config.MIN_SIMILARITY})")


if __name__ == "__main__":
    main()
