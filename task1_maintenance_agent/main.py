"""CLI:  python -m task1_maintenance_agent.main "The pump is leaking" """
import argparse
import json
import logging
import sys

from common.ollama_client import LLMUnavailableError
from task1_maintenance_agent import database
from task1_maintenance_agent.agent import process_complaint


def main() -> None:
    parser = argparse.ArgumentParser(description="Maintenance complaint agent")
    parser.add_argument("complaint", nargs="?", help="complaint in plain English")
    parser.add_argument("--history", action="store_true", help="show stored complaints")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.history:
        print(json.dumps(database.history(), indent=2))
        return
    try:
        complaint = args.complaint or input("Describe the problem: ")
        print(process_complaint(complaint).model_dump_json(indent=2))
    except (ValueError, LLMUnavailableError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
