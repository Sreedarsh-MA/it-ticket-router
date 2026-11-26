"""Category classifier baseline with three split strategies.

The official train/test split contains verbatim duplicates across splits, so it
overstates accuracy. The grouped split keeps a whole message template on one
side and is the number to trust.
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
for d in (MODELS, REPORTS):
    d.mkdir(exist_ok=True)

LABELS = [
    "Active Directory",
    "Computer-Services",
    "EOL",
    "Fileservice",
    "O365",
    "Software",
    "Support general",
]


def make_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0),
    )


def scores(y_true, y_pred):
    return {
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
    }


def main():
    train = pd.read_csv(DATA / "real_train.csv")
    test = pd.read_csv(DATA / "real_test.csv")
    everything = pd.concat([train, test], ignore_index=True)
    results = {}

    model = make_model().fit(train["text"], train["label"])
    pred = model.predict(test["text"])
    results["official_split"] = scores(test["label"], pred)

    train_dedup = train.drop_duplicates("text")
    test_clean = test[~test["text"].isin(set(train_dedup["text"]))]
    model = make_model().fit(train_dedup["text"], train_dedup["label"])
    pred = model.predict(test_clean["text"])
    results["dedup_train_clean_test"] = {
        **scores(test_clean["label"], pred),
        "n_test": int(len(test_clean)),
    }

    f1s, accs = [], []
    for seed in range(5):
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        a, b = next(split.split(everything, groups=everything["group"]))
        model = make_model().fit(everything["text"].iloc[a], everything["label"].iloc[a])
        pred = model.predict(everything["text"].iloc[b])
        f1s.append(f1_score(everything["label"].iloc[b], pred, average="macro"))
        accs.append(accuracy_score(everything["label"].iloc[b], pred))
    results["grouped_shuffle_x5"] = {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "accuracy": round(float(np.mean(accs)), 4),
    }

    majority = train["label"].value_counts().idxmax()
    results["majority_baseline"] = scores(test["label"], [majority] * len(test))

    oof = np.empty(len(everything), dtype=int)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for a, b in folds.split(everything, everything["label"], everything["group"]):
        model = make_model().fit(everything["text"].iloc[a], everything["label"].iloc[a])
        oof[b] = model.predict(everything["text"].iloc[b])

    report = classification_report(
        everything["label"], oof, labels=list(range(len(LABELS))),
        target_names=LABELS, digits=3, zero_division=0,
    )
    matrix = confusion_matrix(everything["label"], oof, labels=list(range(len(LABELS))))
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(REPORTS / "confusion_matrix.csv")
    results["grouped_oof_macro_f1"] = round(f1_score(everything["label"], oof, average="macro"), 4)

    final = make_model().fit(everything["text"], everything["label"])
    joblib.dump(final, MODELS / "tfidf_logreg.joblib")

    vectorizer = final.named_steps["tfidfvectorizer"]
    weights = final.named_steps["logisticregression"].coef_
    features = np.array(vectorizer.get_feature_names_out())
    lines = []
    for i, label in enumerate(LABELS):
        top = features[np.argsort(weights[i])[-12:]][::-1]
        lines.append(f"\n[{label}]\n  " + ", ".join(top))
    (REPORTS / "top_features.txt").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    (REPORTS / "baseline_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(results, indent=2))
    print("\nGrouped 5-fold out-of-fold report:\n")
    print(report)


if __name__ == "__main__":
    main()
