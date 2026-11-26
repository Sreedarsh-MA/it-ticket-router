"""Classify a ticket from the command line or stdin."""
import argparse
import sys
from pathlib import Path

from classifier import HybridTicketClassifier

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Route an IT ticket to a category")
    parser.add_argument("text", nargs="*", help="ticket text; omit to read lines from stdin")
    args = parser.parse_args()

    model = HybridTicketClassifier.load(ROOT / "models" / "hybrid.joblib")
    texts = [" ".join(args.text)] if args.text else [line.strip() for line in sys.stdin if line.strip()]
    for text in texts:
        print(f"\n{text}")
        for label, probability in model.top_k(text):
            print(f"  {probability:6.1%}  {label}")


if __name__ == "__main__":
    main()
