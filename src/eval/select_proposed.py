# Author: William Degrer
import argparse
import json

import numpy as np

from . import core

DATA_DIR = "data/space/processed"
CANDIDATES_FILE = DATA_DIR + "/space_retrieved_reviews.json"
OUT_FILE = DATA_DIR + "/space_proportional_kk_results.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# proposed method: same greedy score as src/space/proportional.py but the penalty on p_R is K/k and not 2
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam", type=float, default=0.75)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    with open(CANDIDATES_FILE, encoding="utf-8") as f:
        cases = json.load(f)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)

    out = []
    for c in cases:
        cands = c["reviews"]
        K = len(cands)
        emb = model.encode([r["text"] for r in cands], normalize_embeddings=True, show_progress_bar=False)
        rel = np.array([r["relevance_score"] for r in cands])
        sim = emb @ emb.T
        idx = core.proportional(rel, sim, args.k, lam=args.lam, penalty=K / args.k)
        selected = []
        for rank, i in enumerate(idx):
            r = dict(cands[i])
            r["rank"] = rank + 1
            selected.append(r)
        out.append({
            "hotel_id": c["hotel_id"],
            "hotel_name": c["hotel_name"],
            "aspect": c["aspect"],
            "query": c["query"],
            "candidate_k": K,
            "selected_count": len(selected),
            "method": "Proportional K/k",
            "lambda_param": args.lam,
            "penalty": K / args.k,
            "selected_reviews": selected,
        })

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("Saved", len(out), "cases to", OUT_FILE)


if __name__ == "__main__":
    main()
