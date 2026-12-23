
"""End-to-end ticket pipeline: classify -> retrieve KB articles with
citations -> extractive summary -> drift check on the ticket stream.

Each component is deliberately simple and inspectable; the value of the
capstone is the composition (and the per-component evaluation in demo.py),
mirroring how a real support-AI product is assembled.
"""
from __future__ import annotations
import re
import numpy as np

from .data import CATEGORIES, KNOWLEDGE_BASE
from .text import SoftmaxClassifier, TfidfVectorizer, tokenize

MAX_TICKET_CHARS = 20_000
MAX_K = 50


def _validate_labels(labels, n_categories: int, name: str) -> np.ndarray:
    """Return labels as int64 after range/type checks.

    Without this, a huge label makes np.bincount allocate an array sized
    by the label value (memory-exhaustion DoS) and negative/float labels
    fail obscurely or silently mis-bin.
    """
    if isinstance(n_categories, bool) or not isinstance(n_categories, (int, np.integer)) or n_categories <= 0:
        raise ValueError("n_categories must be a positive integer")
    arr = np.asarray(labels)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence of labels")
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} labels must be integers")
    arr = arr.astype(np.int64, copy=False)
    if arr.min() < 0 or arr.max() >= n_categories:
        raise ValueError(f"{name} labels must be in [0, {n_categories})")
    return arr


def _clamp_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")
    return max(1, min(int(k), MAX_K))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


class KnowledgeBase:
    """TF-IDF cosine retrieval over KB articles, returning citations."""

    def __init__(self, articles=KNOWLEDGE_BASE):
        self.articles = articles
        self.vectorizer = TfidfVectorizer(min_df=1)
        docs = [a["title"] + ". " + a["text"] for a in articles]
        self.doc_matrix = self.vectorizer.fit_transform(docs)

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not isinstance(query, str) or len(query) > MAX_TICKET_CHARS:
            raise ValueError(f"query must be text of at most {MAX_TICKET_CHARS} characters")
        k = min(_clamp_k(k), len(self.articles))
        q = self.vectorizer.transform([query])[0]
        scores = self.doc_matrix @ q
        order = np.argsort(-scores)[:k]
        return [{"id": self.articles[i]["id"],
                 "title": self.articles[i]["title"],
                 "category": self.articles[i]["category"],
                 "score": round(float(scores[i]), 4),
                 "citation": f"[{self.articles[i]['id']}] {self.articles[i]['title']}"}
                for i in order]


def extractive_summary(text: str, max_sentences: int = 2) -> str:
    """Pick the sentences whose words best cover the ticket's content
    (centroid scoring over token frequencies), in original order."""
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return text
    freq: dict[str, int] = {}
    for tok in tokenize(text):
        freq[tok] = freq.get(tok, 0) + 1
    scores = []
    for sent in sentences:
        toks = tokenize(sent)
        scores.append(sum(freq[t] for t in toks) / max(1, len(toks)))
    chosen = sorted(np.argsort(-np.array(scores))[:max_sentences].tolist())
    return " ".join(sentences[i] for i in chosen)


def category_psi(reference_labels: np.ndarray, current_labels: np.ndarray,
                 n_categories: int = len(CATEGORIES), eps: float = 1e-4) -> float:
    """Population Stability Index over the predicted-category mix."""
    reference = _validate_labels(reference_labels, n_categories, "reference_labels")
    current = _validate_labels(current_labels, n_categories, "current_labels")
    ref = np.bincount(reference, minlength=n_categories) / len(reference)
    cur = np.bincount(current, minlength=n_categories) / len(current)
    ref = np.maximum(ref, eps); cur = np.maximum(cur, eps)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_check(reference_labels, current_labels) -> dict:
    psi = category_psi(reference_labels, current_labels)
    level = "alert" if psi >= 0.25 else "warning" if psi >= 0.10 else "stable"
    return {"category_mix_psi": round(psi, 4), "level": level}


class TicketPipeline:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(min_df=2)
        self.classifier: SoftmaxClassifier | None = None
        self.kb = KnowledgeBase()

    def fit(self, texts: list[str], labels: np.ndarray) -> "TicketPipeline":
        labels = _validate_labels(labels, len(CATEGORIES), "labels")
        X = self.vectorizer.fit_transform(texts)
        self.classifier = SoftmaxClassifier(X.shape[1], len(CATEGORIES)).fit(X, labels)
        return self

    def predict_labels(self, texts: list[str]) -> np.ndarray:
        return self.classifier.predict(self.vectorizer.transform(texts))

    def process(self, ticket: str) -> dict:
        """Full product output for one incoming ticket."""
        if not isinstance(ticket, str) or len(ticket) > MAX_TICKET_CHARS:
            raise ValueError(f"ticket must be text of at most {MAX_TICKET_CHARS} characters")
        probs = self.classifier.predict_proba(
            self.vectorizer.transform([ticket]))[0]
        cat = int(np.argmax(probs))
        articles = self.kb.search(ticket, k=3)
        return {
            "ticket": ticket,
            "predicted_category": CATEGORIES[cat],
            "confidence": round(float(probs[cat]), 4),
            "summary": extractive_summary(ticket),
            "suggested_articles": articles,
            "draft_reply": (
                f"Thanks for contacting us about your {CATEGORIES[cat]} issue. "
                f"This guide may help: {articles[0]['citation']}. "
                "A support specialist will follow up if it does not resolve it."),
        }
