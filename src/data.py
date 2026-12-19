
"""Synthetic support tickets and knowledge-base articles.

Four ticket categories (billing, technical, account, shipping). Each
ticket is 2-4 sentences assembled from category-specific templates with
slot values (order ids, amounts, error codes) plus generic filler,
occasional second-issue mentions and word dropout, so
classification/retrieval must use content words, not memorised strings.
The knowledge base has 3 articles per category. All data are simulated;
no real customer ticket is used.
"""
from __future__ import annotations
import numpy as np

CATEGORIES = ["billing", "technical", "account", "shipping"]

TEMPLATES = {
    "billing": [
        "I was charged twice for my subscription this month",
        "my invoice shows an amount of {amount} dollars that I do not recognise",
        "please refund the duplicate payment on order {order}",
        "the price increased without any notice on my bill",
        "my card was billed after I cancelled the plan",
        "I need a corrected invoice for tax purposes",
    ],
    "technical": [
        "the app crashes with error code {code} when I open settings",
        "the dashboard page loads a blank screen since the update",
        "uploads fail with a timeout error every time",
        "the export button does nothing when I click it",
        "I keep getting a server error {code} on the reports page",
        "the mobile app freezes and then closes unexpectedly",
    ],
    "account": [
        "I cannot log in because my password reset link expired",
        "please change the email address on my account",
        "my two factor authentication codes are not arriving",
        "I need to add a teammate to our workspace account",
        "my account was locked after too many login attempts",
        "how do I delete my account and personal data",
    ],
    "shipping": [
        "my order {order} has not arrived after two weeks",
        "the tracking page says delivered but nothing arrived",
        "please change the delivery address for order {order}",
        "the package arrived damaged and the item is broken",
        "when will my parcel be dispatched from the warehouse",
        "the courier attempted delivery to the wrong address",
    ],
}
FILLER = [
    "this is urgent for our team",
    "I have already tried the help centre",
    "thanks for looking into this",
    "it started happening yesterday",
    "please advise on the next steps",
]

KNOWLEDGE_BASE = [
    {"id": "KB-B1", "category": "billing", "title": "Duplicate charges and refunds",
     "text": "If you were charged twice for a subscription, the duplicate payment is refunded automatically within five business days. You can request a manual refund from the billing page by selecting the duplicate invoice."},
    {"id": "KB-B2", "category": "billing", "title": "Invoices and billing amounts",
     "text": "Invoices are issued monthly and list subscription fees, taxes and any usage charges. Corrected invoices for tax purposes can be downloaded from billing settings after updating your tax details."},
    {"id": "KB-B3", "category": "billing", "title": "Cancelling and final bills",
     "text": "After cancelling a plan you may receive one final bill for usage before the cancellation date. No further card charges occur after the final invoice is settled."},
    {"id": "KB-T1", "category": "technical", "title": "App crashes and error codes",
     "text": "If the app crashes with an error code, update to the latest version and clear the cache. Persistent server errors should be reported with the error code and the page where they occur."},
    {"id": "KB-T2", "category": "technical", "title": "Blank pages and loading failures",
     "text": "A blank dashboard page after an update is usually caused by a stale browser cache. Hard refresh the page or disable extensions, then reload the dashboard."},
    {"id": "KB-T3", "category": "technical", "title": "Upload timeouts",
     "text": "Uploads that fail with a timeout are often larger than the 100 MB limit or interrupted by an unstable connection. Split large files and retry the upload."},
    {"id": "KB-A1", "category": "account", "title": "Password reset and locked accounts",
     "text": "Password reset links expire after one hour; request a new link from the login page. Accounts locked after repeated login attempts unlock automatically after thirty minutes."},
    {"id": "KB-A2", "category": "account", "title": "Two-factor authentication",
     "text": "If two factor authentication codes are not arriving, check spam folders and confirm your phone number in account settings. Backup codes can be used to log in once."},
    {"id": "KB-A3", "category": "account", "title": "Managing account members and data",
     "text": "Workspace owners can add teammates from account settings. To delete your account and personal data, submit a deletion request and confirm by email."},
    {"id": "KB-S1", "category": "shipping", "title": "Late or missing deliveries",
     "text": "If an order has not arrived by the estimated delivery date, check the tracking page for courier updates. Orders marked delivered but not received should be reported within seven days."},
    {"id": "KB-S2", "category": "shipping", "title": "Changing a delivery address",
     "text": "Delivery addresses can be changed before dispatch from the order page. After dispatch, contact the courier with your order number to redirect the parcel."},
    {"id": "KB-S3", "category": "shipping", "title": "Damaged packages",
     "text": "If a package arrives damaged, photograph the item and packaging and open a claim within fourteen days for a replacement or refund."},
]


def _fill(template: str, rng: np.random.Generator) -> str:
    return template.format(amount=int(rng.integers(5, 400)),
                           order=int(rng.integers(10000, 99999)),
                           code=int(rng.integers(400, 599)))


def make_tickets(n: int = 1600, seed: int = 41,
                 category_weights=None) -> tuple[list[str], np.ndarray]:
    """Tickets with labels. `category_weights` skews the category mix,
    which is how the drift check demo simulates a shifting ticket stream."""
    rng = np.random.default_rng(seed)
    probs = None
    if category_weights is not None:
        probs = np.array(category_weights, dtype=float)
        probs = probs / probs.sum()
    texts, labels = [], []
    for _ in range(n):
        cat = int(rng.choice(len(CATEGORIES), p=probs))
        templates = TEMPLATES[CATEGORIES[cat]]
        n_sent = int(rng.integers(2, 4))
        sentences = [_fill(templates[int(rng.integers(len(templates)))], rng)]
        for _ in range(n_sent - 1):
            if rng.random() < 0.6:
                sentences.append(_fill(templates[int(rng.integers(len(templates)))], rng))
            else:
                sentences.append(FILLER[int(rng.integers(len(FILLER)))])
        # Real tickets are messy: sometimes mention a second issue, and
        # words get dropped (typos/abbreviations the tokenizer misses).
        if rng.random() < 0.18:
            other = int(rng.integers(len(CATEGORIES)))
            if other != cat:
                t = TEMPLATES[CATEGORIES[other]]
                sentences.append(_fill(t[int(rng.integers(len(t)))], rng))
        text = ". ".join(s.capitalize() for s in sentences) + "."
        words = text.split()
        words = [w for w in words if rng.random() > 0.05]
        texts.append(" ".join(words))
        labels.append(cat)
    return texts, np.array(labels)
