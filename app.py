
import argparse, json
import joblib
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = "artifacts/tfidf_retriever.joblib"

def load_model(path=MODEL_PATH):
    bundle = joblib.load(path)
    return bundle["vectorizer"], bundle["X_train"], bundle["train_questions"], bundle["train_answers"]

def answer(question: str, top_k: int = 1, model_path: str = MODEL_PATH):
    vec, X_train, train_qs, train_as = load_model(model_path)
    sims = cosine_similarity(vec.transform([question]), X_train)[0]
    idxs = sims.argsort()[::-1][:top_k]
    results = []
    for i, idx in enumerate(idxs):
        results.append({
            "rank": i+1,
            "score": float(sims[idx]),
            "question": train_qs[idx],
            "answer": train_as[idx]
        })
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True, help="User question to query")
    ap.add_argument("--top_k", type=int, default=1, help="How many results to return")
    ap.add_argument("--model_path", default=MODEL_PATH, help="Path to joblib model bundle")
    args = ap.parse_args()

    results = answer(args.question, top_k=args.top_k, model_path=args.model_path)
    for r in results:
        print(f"Rank {r['rank']} | score={r['score']:.4f}")
        print(f"Q: {r['question']}")
        print(f"A: {r['answer']}\n")

if __name__ == "__main__":
    main()
