# ai-portfolio-capstone — support-ticket AI product

The capstone of this portfolio: an end-to-end AI product for customer
support that **composes** the techniques from earlier projects into one
pipeline, with every component evaluated separately.

```
incoming ticket
   │
   ├─► classification      TF-IDF + softmax regression  → category + confidence
   ├─► KB retrieval        TF-IDF cosine over articles  → cited suggestions
   ├─► extractive summary  centroid sentence scoring    → 2-sentence brief
   └─► drift check         PSI on predicted-category mix → stream alert
   │
   └─► draft reply citing the top knowledge-base article
```

All data are **synthetic**: 1,600 generated support tickets across four
categories (billing, technical, account, shipping) and a 12-article
knowledge base. No real customer data, no pretrained model, no LLM —
every component is implemented from scratch in numpy, so the whole
system is inspectable.

## Components

- `src/data.py` — templated ticket generator (slot values, filler,
  second-issue mentions, word dropout) and the knowledge base; category weights can skew the stream
  to simulate drift.
- `src/text.py` — TF-IDF vectorizer (sublinear TF, smoothed IDF,
  stopword removal) and softmax classifier with manual Adam.
- `src/pipeline.py` — `KnowledgeBase` retrieval returning citations
  (`[KB-B1] Duplicate charges and refunds`), `extractive_summary`,
  `drift_check` (PSI over the predicted-category distribution), and
  `TicketPipeline.process()` producing the full product output.
- `demo.py` — evaluation mode, or a CLI for a single ticket:
  `python3 demo.py --ticket "the app crashes with error code 503"`.

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                       # evaluation, writes results.json
python3 demo.py --ticket "I was charged twice this month"
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

Held-out test set: 400 synthetic tickets; vocabulary
128 terms.

| Component | Metric | Value |
|---|---|---|
| Classification | Accuracy | 0.975 |
| Classification | Per-category accuracy | {'billing': 0.9327, 'technical': 0.9894, 'account': 1.0, 'shipping': 0.9815} |
| KB retrieval | Top-1 article category match | 0.925 |
| Summary | ROUGE-1 F1 vs full ticket | 0.8898 |
| Drift check | Shifted stream (65% technical) | PSI 0.6547 → alert |
| Drift check | Clean stream | PSI 0.0123 → stable |

The drift check is the production-safety piece: after a bad release, the
incoming ticket mix shifts toward technical issues and the PSI alert
fires, while a clean stream stays stable. The example ticket in
`results.json` shows the full output (category, confidence, summary,
cited articles, draft reply).

## Production scale-up path

1. **Data**: replace templates with real, labelled tickets; add
   human-in-the-loop labelling for low-confidence predictions and a
   feedback loop from agent resolutions.
2. **Models**: swap TF-IDF for sentence embeddings / a fine-tuned
   transformer classifier; hybrid BM25 + dense retrieval with a
   cross-encoder reranker over a real KB; abstractive draft replies from
   an LLM constrained to retrieved citations, with guardrails.
3. **Serving**: API service with the pipeline as composable stages,
   caching of KB embeddings, latency/error budgets, shadow deployment
   before auto-suggesting replies to agents.
4. **Monitoring**: the PSI drift check on a schedule over live traffic,
   plus confidence-distribution and per-category accuracy tracking once
   labels arrive; alerting wired to the same thresholds used here.
5. **Safety/quality**: PII redaction before logging, citation-required
   drafts, escalation to humans below a confidence threshold, and
   periodic evaluation on a frozen golden set.

## Limitations

- Synthetic templated tickets are far cleaner than real ones (typos,
  multiple issues per ticket, sarcasm, attachments); accuracies here do
  not estimate real-world performance.
- TF-IDF has no semantic understanding: paraphrases with no shared words
  fail retrieval, and the classifier cannot use word order.
- Extractive summary ROUGE-1 against the full ticket is a coverage proxy,
  not a human quality judgement.
- Drift check watches only the category mix; wording drift within a
  category would need feature-level PSI/KS (see the drift-monitoring
  project).
- Draft replies are templated, not generated; a real product needs the
  LLM + guardrail layer described above.
