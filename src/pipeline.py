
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
    ref = np.bincount(reference_labels, minlength=n_categories) / len(reference_labels)
    cur = np.bincount(current_labels, minlength=n_categories) / len(current_labels)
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
        X = self.vectorizer.fit_transform(texts)
        self.classifier = SoftmaxClassifier(X.shape[1], len(CATEGORIES)).fit(X, labels)
        return self

    def predict_labels(self, texts: list[str]) -> np.ndarray:
        return self.classifier.predict(self.vectorizer.transform(texts))

    def process(self, ticket: str) -> dict:
        """Full product output for one incoming ticket."""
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
