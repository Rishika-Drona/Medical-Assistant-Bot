This repository provides a model retrieval-based Medical Q&A system trained on a CSV of question–answer pairs.

See `MLE_model.ipynb` for a full, runnable notebook version. For scripts, we can use `build_index.py`, `app.py`, and `eval.py`.

When prompted with a question, it finds the most similar question in the training data using TF-IDF (1–2 word n-grams, English stop-words) and cosine similarity, then returns the paired answer from that training example. It’s lightweight, fast, and easy to reason about—perfect for a baseline.

**The model consists of the following:**

- Each row in the CSV has one “canonical” answer for its question.
- The system is retrieval-only: no external knowledge, no text generation.
- Simple cleanup: trim text, drop NaNs and duplicates, remove English stop-words.
- Reproducible splits with random_state=42. Default is 80% train / 20% test (and you can carve out a small validation split if you want to tune things).
- Metrics are chosen to cover strictness (Exact Match), partial overlap (ROUGE-1), fuzzy similarity (SeqMatch), and candidate coverage (Recall@k).

**HOW IT PERFORMED(held-out test, seed=42)**
num_train: 13086
num_test:  3272
Exact_Match@1:         0.0028
ROUGE-1 F1@1 (mean):   0.2760
SeqMatch (mean):       0.0883
Recall@3 (exact str):  0.0058

**WHAT IT MEANS:**
- Exact Match@1 is very low. That’s expected for a purely lexical baseline on medical questions, where phrasing varies a lot.
- ROUGE-1 is moderate, which suggests we often capture some of the right tokens even if the answer isn’t an exact match.
- Recall@3 is low, telling us the correct answer often isn’t even in the top-3 lexical matches—so stronger retrieval and re-ranking should help.

**SCOPE FOR MORE IMPROVEMENT:**


**-> For Better retrieval:**

- We can blend word + character TF-IDF (add char-grams 3–5) to handle morphology and typos.
- Try BM25 (e.g. - rank-bm25) which is often stronger than vanilla TF-IDF for exact-term search.
- Add dense embeddings (e.g., MiniLM via sentence-transformers) for better similarity.


**-> For improved answers:**

- Can add a small generator head (e.g., distilled T5/Flan-T5) to compose a concise answer from multiple retrieved snippets, with citations.
- Adding safety/formatting guardrails (medical disclaimers, structured outputs etc).

**-> For better preprocessing & data:**

- Can perform normalization (lemmatization, acronym expansion, medical lexicon).
- Use  of paraphrasing augmentation so the retriever is robust to different phrasings.

**-> Polishing of the product:**

- In the end, wrapping it with FastAPI or Streamlit, add Docker, and basic CI.
- Building a small evaluation dashboard to track metrics and error buckets over time.
