
"""TF-IDF vectorisation and softmax (multinomial logistic) classification,
implemented from scratch in numpy."""
from __future__ import annotations
import re
import numpy as np

STOPWORDS = {"i", "my", "the", "a", "an", "to", "of", "for", "and", "is",
             "it", "this", "that", "on", "in", "after", "with", "please"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", text.lower())
            if t not in STOPWORDS and len(t) > 2]


class TfidfVectorizer:
    def __init__(self, min_df: int = 2):
        self.min_df = min_df

    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        df: dict[str, int] = {}
        for doc in documents:
            for tok in set(tokenize(doc)):
                df[tok] = df.get(tok, 0) + 1
        vocab = sorted(w for w, c in df.items() if c >= self.min_df)
        self.vocab_ = {w: i for i, w in enumerate(vocab)}
        n = len(documents)
        self.idf_ = np.array([np.log((1 + n) / (1 + df[w])) + 1.0
                              for w in vocab])
        return self

    def transform(self, documents: list[str]) -> np.ndarray:
        out = np.zeros((len(documents), len(self.vocab_)))
        for i, doc in enumerate(documents):
            for tok in tokenize(doc):
                if tok in self.vocab_:
                    out[i, self.vocab_[tok]] += 1
        out = np.log1p(out) * self.idf_  # sublinear tf * idf
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out / norms

    def fit_transform(self, documents):
        return self.fit(documents).transform(documents)


class SoftmaxClassifier:
    """Multinomial logistic regression trained with Adam (manual grads)."""

    def __init__(self, dim: int, n_classes: int, seed: int = 3):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.05, (dim, n_classes))
        self.b = np.zeros(n_classes)

    def fit(self, X, y, epochs: int = 250, lr: float = 0.03, l2: float = 1e-4):
        mW, vW = np.zeros_like(self.W), np.zeros_like(self.W)
        mb, vb = np.zeros_like(self.b), np.zeros_like(self.b)
        n = len(y)
        for step in range(1, epochs + 1):
            logits = X @ self.W + self.b
            logits -= logits.max(1, keepdims=True)
            probs = np.exp(logits); probs /= probs.sum(1, keepdims=True)
            probs[np.arange(n), y] -= 1
            probs /= n
            gW = X.T @ probs + l2 * self.W
            gb = probs.sum(0)
            for param, grad, m, v in ((self.W, gW, mW, vW), (self.b, gb, mb, vb)):
                m[:] = 0.9 * m + 0.1 * grad
                v[:] = 0.999 * v + 0.001 * grad ** 2
                param -= lr * (m / (1 - 0.9 ** step)) / \
                    (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        return self

    def predict_proba(self, X):
        logits = X @ self.W + self.b
        logits -= logits.max(1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
