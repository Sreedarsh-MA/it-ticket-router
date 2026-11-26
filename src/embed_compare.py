"""Compare TF-IDF against sentence embeddings on the same grouped folds."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
LABELS = [
    "Active Directory", "Computer-Services", "EOL", "Fileservice",
    "O365", "Software", "Support general",
]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embeddings(texts):
    cache = DATA / "embeddings_minilm.npy"
    if cache.exists():
        return np.load(cache)
    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(cache, emb)
    return emb


def run_folds(features, y, groups, build_features=None):
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    oof = np.empty(len(y), dtype=int)
    index = np.arange(len(y))
    for a, b in folds.split(features if features is not None else index, y, groups):
        if build_features is not None:
            xa, xb = build_features(a, b)
        else:
            xa, xb = features[a], features[b]
        model = LogisticRegression(max_iter=3000, class_weight="balanced", C=5.0)
        model.fit(xa, y[a])
        oof[b] = model.predict(xb)
    return oof


def main():
    everything = pd.concat(
        [pd.read_csv(DATA / "real_train.csv"), pd.read_csv(DATA / "real_test.csv")],
        ignore_index=True,
    )
    texts = everything["text"].tolist()
    y = everything["label"].to_numpy()
    groups = everything["group"].to_numpy()

    emb = load_embeddings(texts)
    results = {}

    emb_oof = run_folds(emb, y, groups)
    results["minilm_embeddings"] = {
        "macro_f1": round(f1_score(y, emb_oof, average="macro"), 4),
        "accuracy": round(accuracy_score(y, emb_oof), 4),
    }

    cache = {}

    def hybrid(a, b):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        xa = vectorizer.fit_transform([texts[i] for i in a])
        xb = vectorizer.transform([texts[i] for i in b])
        return hstack([xa, csr_matrix(emb[a])]).tocsr(), hstack([xb, csr_matrix(emb[b])]).tocsr()

    hybrid_oof = run_folds(None, y, groups, build_features=hybrid)
    results["tfidf_plus_minilm"] = {
        "macro_f1": round(f1_score(y, hybrid_oof, average="macro"), 4),
        "accuracy": round(accuracy_score(y, hybrid_oof), 4),
    }

    baseline = json.loads((REPORTS / "baseline_results.json").read_text())
    results["tfidf_baseline_reference"] = {
        "macro_f1": baseline["grouped_oof_macro_f1"],
        "source": "grouped 5-fold OOF from baseline.py",
    }

    (REPORTS / "embed_results.json").write_text(json.dumps(results, indent=2) + "\n")
    (REPORTS / "embed_report.txt").write_text(classification_report(
        y, hybrid_oof, target_names=LABELS, digits=3, zero_division=0,
    ))
    print(json.dumps(results, indent=2))
    print("\nBest hybrid per-class report:\n")
    print(classification_report(y, hybrid_oof, target_names=LABELS, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
