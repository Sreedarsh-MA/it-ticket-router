"""Hybrid TF-IDF + MiniLM ticket classifier.

Embeddings alone underperform on these short, keyword-heavy tickets; concatenating
them with TF-IDF gave the best grouped-CV score, so the saved model is the hybrid.
"""
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LABELS = [
    "Active Directory", "Computer-Services", "EOL", "Fileservice",
    "O365", "Software", "Support general",
]


class HybridTicketClassifier:
    def __init__(self, embedding_model=DEFAULT_EMBEDDING_MODEL):
        self.embedding_model = embedding_model
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=5.0)
        self._encoder = None

    def _encode(self, texts):
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.embedding_model)
        return self._encoder.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
        )

    def _features(self, texts, fit=False):
        tfidf = (
            self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts)
        )
        return hstack([tfidf, csr_matrix(self._encode(list(texts)))]).tocsr()

    def fit(self, texts, labels):
        features = self._features(texts, fit=True)
        self.clf.fit(features, labels)
        return self

    def predict(self, texts):
        return self.clf.predict(self._features(texts))

    def predict_proba(self, texts):
        return self.clf.predict_proba(self._features(texts))

    def top_k(self, text, k=3):
        proba = self.predict_proba([text])[0]
        order = np.argsort(proba)[::-1][:k]
        return [(LABELS[self.clf.classes_[i]], float(proba[i])) for i in order]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "vectorizer": self.vectorizer,
            "clf": self.clf,
            "embedding_model": self.embedding_model,
        }, path)

    @classmethod
    def load(cls, path):
        data = joblib.load(path)
        obj = cls(data["embedding_model"])
        obj.vectorizer = data["vectorizer"]
        obj.clf = data["clf"]
        return obj
