"""Train the final hybrid model on all labeled real tickets."""
from pathlib import Path

import pandas as pd

from classifier import HybridTicketClassifier

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "hybrid.joblib"


def main():
    train = pd.read_csv(ROOT / "data" / "real_train.csv")
    test = pd.read_csv(ROOT / "data" / "real_test.csv")
    everything = pd.concat([train, test], ignore_index=True)

    model = HybridTicketClassifier().fit(everything["text"].tolist(), everything["label"].to_numpy())
    model.save(MODEL_PATH)
    print(f"saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")
    print(f"trained on {len(everything)} tickets, {len(model.clf.classes_)} classes")


if __name__ == "__main__":
    main()
