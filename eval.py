
import argparse, re, json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from difflib import SequenceMatcher

def normalize_text(t: str) -> str:
    t = t.lower().strip()
    import re as _re
    t = _re.sub(r"\s+", " ", t)
    return t

def rouge1_f1(pred: str, gold: str) -> float:
    pt = normalize_text(pred).split()
    gt = normalize_text(gold).split()
    if not pt or not gt:
        return 0.0
    from collections import Counter
    pc, gc = Counter(pt), Counter(gt)
    overlap = sum(min(pc[w], gc[w]) for w in pc.keys() & gc.keys())
    prec = overlap / len(pt)
    rec  = overlap / len(gt)
    return 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0

def seqmatch_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()

def infer_columns(df):
    lower_cols = {c.lower(): c for c in df.columns}
    q_col = None
    a_col = None
    for key in lower_cols:
        if key in ["question", "questions", "prompt", "query"] and q_col is None:
            q_col = lower_cols[key]
        if key in ["answer", "answers", "response", "reply"] and a_col is None:
            a_col = lower_cols[key]
    if q_col is None:
        q_col = df.columns[0]
    if a_col is None and len(df.columns) > 1:
        a_col = df.columns[1]
    return q_col, a_col

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to Q/A CSV")
    ap.add_argument("--test_size", type=float, default=0.2)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    q_col, a_col = infer_columns(df)
    df = df[[q_col, a_col]].rename(columns={q_col: "question", a_col: "answer"})
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    df = df.dropna(subset=["question", "answer"]).drop_duplicates().reset_index(drop=True)

    train_df, test_df = train_test_split(df, test_size=args.test_size, random_state=42, shuffle=True)

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=1)
    X_train = vec.fit_transform(train_df["question"].values)

    def retrieve(q, top_k=3):
        from sklearn.metrics.pairwise import cosine_similarity as _cos
        sims = _cos(vec.transform([q]), X_train)[0]
        idxs = sims.argsort()[::-1][:top_k]
        return [(train_df.iloc[i]["answer"], float(sims[i])) for i in idxs]

    exact_hits = top3_hits = 0
    rouges_list, ratios_list = [], []
    for _, row in test_df.iterrows():
        top = retrieve(row["question"], top_k=3)
        pred = top[0][0] if top else ""
        gold = row["answer"]
        if pred.strip().lower() == gold.strip().lower():
            exact_hits += 1
        rouges_list.append(rouge1_f1(pred, gold))
        ratios_list.append(seqmatch_ratio(pred, gold))
        if any(a.strip().lower()==gold.strip().lower() for a,_ in top):
            top3_hits += 1

    n = len(test_df)
    out = {
        "num_train": int(len(train_df)),
        "num_test": int(n),
        "Exact_Match@1": round(exact_hits/n, 4) if n else None,
        "ROUGE1_F1@1_mean": round(float(np.mean(rouges_list)), 4) if rouges_list else 0.0,
        "SeqMatch_Ratio_mean": round(float(np.mean(ratios_list)), 4) if ratios_list else 0.0,
        "Recall@3_exact_string": round(top3_hits/n, 4) if n else None,
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
