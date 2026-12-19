
"""Train the pipeline, evaluate every component, and run the demo CLI.

Usage:
  python3 demo.py                      # evaluation + example ticket
  python3 demo.py --ticket "text..."   # process one ticket end-to-end

Writes results.json (evaluation mode).
"""
import argparse
import json
from pathlib import Path
import numpy as np

from src.data import CATEGORIES, make_tickets
from src.pipeline import TicketPipeline, drift_check, extractive_summary
from src.text import tokenize


def rouge1_f1(summary: str, reference: str) -> float:
    """ROUGE-1 F1 of the summary against the full ticket (coverage proxy)."""
    s, r = tokenize(summary), tokenize(reference)
    if not s or not r:
        return 0.0
    overlap = sum(min(s.count(t), r.count(t)) for t in set(s))
    precision, recall = overlap / len(s), overlap / len(r)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate(pipeline, texts, labels) -> dict:
    predicted = pipeline.predict_labels(texts)
    accuracy = float(np.mean(predicted == labels))
    per_category = {}
    for c, name in enumerate(CATEGORIES):
        mask = labels == c
        per_category[name] = round(float(np.mean(predicted[mask] == c)), 4)
    # Retrieval: top-1 article category should match the ticket category.
    retrieval_hits, summary_scores = 0, []
    for text, label in zip(texts, labels):
        top = pipeline.kb.search(text, k=1)[0]
        retrieval_hits += int(top["category"] == CATEGORIES[label])
        summary_scores.append(rouge1_f1(extractive_summary(text), text))
    return {
        "classification_accuracy": round(accuracy, 4),
        "per_category_accuracy": per_category,
        "kb_retrieval_top1_category_match": round(retrieval_hits / len(texts), 4),
        "summary_rouge1_f1_vs_ticket": round(float(np.mean(summary_scores)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Support-ticket AI demo")
    parser.add_argument("--ticket", type=str, default=None,
                        help="process a single ticket instead of evaluating")
    args = parser.parse_args()

    train_texts, train_labels = make_tickets(n=1200, seed=41)
    pipeline = TicketPipeline().fit(train_texts, train_labels)

    if args.ticket:
        print(json.dumps(pipeline.process(args.ticket), indent=2))
        return

    test_texts, test_labels = make_tickets(n=400, seed=99)
    metrics = evaluate(pipeline, test_texts, test_labels)

    # Drift: reference stream (balanced) vs a shifted stream (mostly
    # technical tickets, as after a bad release).
    ref_texts, _ = make_tickets(n=500, seed=7)
    shifted_texts, _ = make_tickets(n=500, seed=8,
                                    category_weights=[0.1, 0.65, 0.1, 0.15])
    clean_texts, _ = make_tickets(n=500, seed=9)
    drift_shifted = drift_check(pipeline.predict_labels(ref_texts),
                                pipeline.predict_labels(shifted_texts))
    drift_clean = drift_check(pipeline.predict_labels(ref_texts),
                              pipeline.predict_labels(clean_texts))

    example = pipeline.process(
        "I was charged twice for my subscription this month. "
        "My invoice shows a duplicate payment. This is urgent for our team.")
    results = {
        "data": "synthetic support tickets (1200 train / 400 test, 4 categories) "
                "and a 12-article synthetic knowledge base",
        "vocabulary_size": len(pipeline.vectorizer.vocab_),
        "component_metrics": metrics,
        "drift_check_shifted_stream": drift_shifted,
        "drift_check_clean_stream": drift_clean,
        "example_ticket_output": example,
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("Component metrics:", json.dumps(metrics, indent=2))
    print("Drift (shifted stream):", drift_shifted)
    print("Drift (clean stream):  ", drift_clean)
    print("\nExample ticket output:")
    print(json.dumps(example, indent=2))
    print("\nWrote results.json")


if __name__ == "__main__":
    main()
