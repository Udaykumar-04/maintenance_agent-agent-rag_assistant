"""CLI:  python -m task4_rag_assistant.main "Why is my motor vibrating?" """
import argparse
import json
import logging
import sys

from common.ollama_client import LLMUnavailableError
from task4_rag_assistant.rag_pipeline import RagAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description="Maintenance RAG assistant")
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("rag").setLevel(logging.INFO)  # logs the retrieved chunks
    try:
        question = args.question or input("Ask a maintenance question: ")
        print(json.dumps(RagAssistant().ask(question), indent=2))
    except (ValueError, LLMUnavailableError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
