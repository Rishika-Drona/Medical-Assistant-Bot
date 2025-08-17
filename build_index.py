# importing Libraries
import argparse, os, re, json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib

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
    ap.add_argument("--out", default="artifacts/tfidf_retriever.joblib", help="Output joblib path")
    ap.add_argument("--test_size", type=float, default=0.2, help="Heldout size for eval split (saved metadata only)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.read_csv(args.csv)
    q_col, a_col = infer_columns(df)
    df = df[[q_col, a_col]].rename(columns={q_col: "question", a_col: "answer"})
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    df = df.dropna(subset=["question", "answer"]).drop_duplicates().reset_index(drop=True)

    train_df, test_df = train_test_split(df, test_size=args.test_size, random_state=42, shuffle=True)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=1)
    X_train = vec.fit_transform(train_df["question"].values)

    bundle = {
        "vectorizer": vec,
        "X_train": X_train,
        "train_questions": train_df["question"].tolist(),
        "train_answers": train_df["answer"].tolist(),
        "meta": {"num_train": int(len(train_df)), "num_test": int(len(test_df))}
    }
    joblib.dump(bundle, args.out)
    print(json.dumps(bundle["meta"], indent=2))

if __name__ == "__main__":
    main()
