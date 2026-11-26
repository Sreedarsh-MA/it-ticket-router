"""Download and normalize the ticket datasets into plain CSVs.

Real data: tasksource/it-support-tickets (CC BY 4.0, DOI 10.5281/zenodo.7648117).
Synthetic data: Console-AI/IT-helpdesk-synthetic-tickets (MIT).
"""
from pathlib import Path
import re
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

REAL_BASE = "https://huggingface.co/datasets/tasksource/it-support-tickets/resolve/main/data/"
REAL_FILES = {
    "train": "train-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}
SYNTHETIC_URL = "https://huggingface.co/datasets/Console-AI/IT-helpdesk-synthetic-tickets/resolve/main/tickets.csv"

LABELS = [
    "Active Directory",
    "Computer-Services",
    "EOL",
    "Fileservice",
    "O365",
    "Software",
    "Support general",
]


def download(url, path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "").strip())


def skeleton(text):
    """Collapse placeholders and digits so near-identical messages share a group."""
    s = str(text or "").lower()
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"[^a-z ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()[:120] or "(empty)"


def build_real():
    for split, name in REAL_FILES.items():
        path = download(REAL_BASE + name, DATA / f"raw_{split}.parquet")
        df = pd.read_parquet(path)
        out = pd.DataFrame({
            "text": df["text"].map(normalize),
            "label": df["label"].astype(int),
        })
        out["class"] = out["label"].map(dict(enumerate(LABELS)))
        out["group"] = out["text"].map(skeleton)
        out.to_csv(DATA / f"real_{split}.csv", index=False)
        print(f"real_{split}.csv: {len(out)} rows, {out['group'].nunique()} groups")


def build_synthetic():
    path = download(SYNTHETIC_URL, DATA / "raw_synthetic.csv")
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "text": (df["subject"].fillna("") + ". " + df["description"].fillna("")).map(normalize),
        "priority": df["priority"],
        "category": df["category"],
    })
    out["group"] = out["text"].map(skeleton)
    out.to_csv(DATA / "synthetic.csv", index=False)
    print(f"synthetic.csv: {len(out)} rows, {out['group'].nunique()} groups")


if __name__ == "__main__":
    build_real()
    build_synthetic()
