
import unittest
import numpy as np

from src.data import CATEGORIES, make_tickets
from src.pipeline import (KnowledgeBase, TicketPipeline, category_psi,
                          drift_check, extractive_summary, split_sentences)
from src.text import TfidfVectorizer, tokenize


class TestText(unittest.TestCase):
    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("I was charged twice"), ["was", "charged", "twice"])

    def test_tfidf_shapes_and_normalisation(self):
        vec = TfidfVectorizer(min_df=1)
        X = vec.fit_transform(["refund my payment", "app crashes often"])
        self.assertEqual(X.shape[0], 2)
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-6)


class TestComponents(unittest.TestCase):
    def test_kb_retrieval_finds_billing_article(self):
        kb = KnowledgeBase()
        top = kb.search("charged twice duplicate payment refund", k=1)[0]
        self.assertEqual(top["category"], "billing")
        self.assertIn(top["id"], top["citation"])

    def test_extractive_summary_shortens(self):
        text = ("The app crashes on startup. It shows error code 500. "
                "Thanks for looking into this. The crash happens every morning.")
        summary = extractive_summary(text, max_sentences=2)
        self.assertEqual(len(split_sentences(summary)), 2)
        self.assertIn("crash", summary.lower())

    def test_drift_check_levels(self):
        ref = np.array([0, 1, 2, 3] * 100)
        self.assertEqual(drift_check(ref, ref.copy())["level"], "stable")
        shifted = np.array([1] * 350 + [0, 2, 3] * 17)
        self.assertEqual(drift_check(ref, shifted)["level"], "alert")
        self.assertGreater(category_psi(ref, shifted), 0.25)


class TestPipeline(unittest.TestCase):
    def test_end_to_end_classifies_and_cites(self):
        texts, labels = make_tickets(n=600, seed=5)
        pipeline = TicketPipeline().fit(texts, labels)
        out = pipeline.process("My order has not arrived and tracking says "
                               "delivered. The package is missing.")
        self.assertEqual(out["predicted_category"], "shipping")
        self.assertGreater(out["confidence"], 0.5)
        self.assertEqual(len(out["suggested_articles"]), 3)
        self.assertIn("[KB-", out["draft_reply"])
        accuracy = np.mean(pipeline.predict_labels(texts) == labels)
        self.assertGreater(accuracy, 0.9)



class TestSecurityBounds(unittest.TestCase):
    def test_category_psi_rejects_huge_and_negative_labels(self):
        ref = np.array([0, 1, 2, 3])
        with self.assertRaises(ValueError):
            category_psi(ref, np.array([0, 10**9]))
        with self.assertRaises(ValueError):
            category_psi(np.array([-1, 0]), ref)
        with self.assertRaises(ValueError):
            category_psi(ref, np.array([0.0, 1.0]))
        with self.assertRaises(ValueError):
            drift_check(ref, np.array([4]))

    def test_oversized_ticket_rejected(self):
        with self.assertRaises(ValueError):
            TicketPipeline().process("x" * 20_001)

    def test_search_k_is_clamped(self):
        kb = KnowledgeBase()
        self.assertLessEqual(len(kb.search("refund", k=10**9)), 50)
        self.assertEqual(len(kb.search("refund", k=0)), 1)
        self.assertEqual(len(kb.search("refund", k=-5)), 1)

if __name__ == "__main__":
    unittest.main()
