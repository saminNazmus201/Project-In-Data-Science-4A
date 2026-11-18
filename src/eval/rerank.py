# Author: William Degrer
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import core
from .selection_stats import case_metrics, paired_test

PREPARED_FILE = "data/space/processed/space_prepared.json"
CACHE = "data/space/emb_cache/all-MiniLM-L6-v2.npz"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ASPECT_QUERIES = {
    "cleanliness": "hotel room cleanliness and bathroom hygiene",
    "service": "hotel staff service friendliness and responsiveness",
}
FIRST_STAGE = 50
TOP_K = 20
K_FINAL = 5
METRICS = ["js", "tvd_stars", "minority_lost", "pos_bias", "relevance", "diversity"]


def minmax(x):
    x = np.array(x, dtype=float)
    if x.max() == x.min():
        return np.ones(len(x))
    return (x - x.min()) / (x.max() - x.min())


def run_config(name, pools, n_random, out):
    rng = np.random.default_rng(0)
    for cands, emb in pools:
        rel = np.array([c["relevance_score"] for c in cands])
        sim = emb @ emb.T
        K = len(cands)
        sel = {
            "Top-K": core.topk(rel, K_FINAL),
            "MMR": core.mmr(rel, sim, K_FINAL),
            "Proportional": core.proportional(rel, sim, K_FINAL),
            "Proportional (penalty K/k)": core.proportional(rel, sim, K_FINAL, penalty=K / K_FINAL),
            "Proportional (penalty K/k, lambda 0.75)": core.proportional(rel, sim, K_FINAL, lam=0.75,
                                                                          penalty=K / K_FINAL),
        }
        for m in sel:
            out.setdefault((name, m), []).append(case_metrics(sel[m], cands, emb))
        draws = []
        for _ in range(n_random):
            draws.append(case_metrics(list(rng.choice(K, K_FINAL, replace=False)), cands, emb))
        row = {}
        for k in METRICS:
            vals = [d[k] for d in draws]
            row[k] = np.nan if all(np.isnan(v) for v in vals) else float(np.nanmean(vals))
        out.setdefault((name, "Random"), []).append(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="results/rerank")
    parser.add_argument("--n_random", type=int, default=500)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(PREPARED_FILE, encoding="utf-8") as f:
        hotels = json.load(f)
    reviews = []
    for h in hotels:
        for r in h["reviews"]:
            c = dict(r)
            c["hotel_id"] = str(h["entity_id"])
            reviews.append(c)
    docs = np.load(CACHE)["docs"]

    from sentence_transformers import CrossEncoder, SentenceTransformer
    bi = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    ce = CrossEncoder(RERANKER, max_length=512)

    pools_cos = []
    pools_cos_norm = []
    pools_rerank = []
    overlap = []
    n = 0
    for aspect in ASPECT_QUERIES:
        query = ASPECT_QUERIES[aspect]
        q = bi.encode(query, normalize_embeddings=True)
        for h in hotels:
            hid = str(h["entity_id"])
            idx_h = [i for i in range(len(reviews)) if reviews[i]["hotel_id"] == hid]
            sims = docs[idx_h] @ q
            order = sorted(range(len(idx_h)), key=lambda j: -sims[j])
            first = [idx_h[j] for j in order[:FIRST_STAGE]]
            first_sims = [float(sims[j]) for j in order[:FIRST_STAGE]]

            # no reranking, top 20 by cosine
            cands = []
            for i, s in zip(first[:TOP_K], first_sims[:TOP_K]):
                c = dict(reviews[i])
                c["relevance_score"] = s
                cands.append(c)
            pools_cos.append([cands, docs[first[:TOP_K]]])
            norm = minmax(first_sims[:TOP_K])
            cands2 = []
            for c, s in zip(cands, norm):
                c2 = dict(c)
                c2["relevance_score"] = float(s)
                cands2.append(c2)
            pools_cos_norm.append([cands2, docs[first[:TOP_K]]])

            # rerank the top 50 with the cross encoder and keep 20
            scores = ce.predict([(query, reviews[i]["text"]) for i in first], batch_size=16, show_progress_bar=False)
            order2 = sorted(range(len(first)), key=lambda j: -scores[j])[:TOP_K]
            norm = minmax([scores[j] for j in order2])
            cands3 = []
            for j, s in zip(order2, norm):
                c = dict(reviews[first[j]])
                c["relevance_score"] = float(s)
                cands3.append(c)
            pools_rerank.append([cands3, docs[[first[j] for j in order2]]])
            overlap.append(len(set(first[:TOP_K]) & set(first[j] for j in order2)) / TOP_K)
            n += 1
            if n % 20 == 0:
                print("  %d/100" % n, flush=True)

    out = {}
    run_config("cosine (current)", pools_cos, args.n_random, out)
    run_config("cosine, relevance min-max", pools_cos_norm, args.n_random, out)
    run_config("reranked, relevance min-max", pools_rerank, args.n_random, out)

    rows = []
    for (cfg, m) in out:
        row = {"config": cfg, "method": m}
        for k in METRICS:
            row[k] = float(np.nanmean([r[k] for r in out[(cfg, m)]]))
        if m != "Random":
            t = paired_test([r["js"] for r in out[(cfg, m)]], [r["js"] for r in out[(cfg, "Random")]])
            row["js_vs_random_p"] = t["p"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out_dir + "/summary.csv", index=False)

    lines = ["# Reranking with a cross encoder (SPACE, 100 aspect cases)", "",
             "First stage: top %d with MiniLM cosine. Reranker: %s, keeps the top %d as candidate pool. "
             "The pool overlap with the cosine top 20 is %.0f%% on average. Relevance in the reranked "
             "config is the reranker score, min-max scaled inside the pool (so the relevance column "
             "is not comparable between configs)." % (
                 FIRST_STAGE, RERANKER, TOP_K, 100 * np.mean(overlap)), "",
             "| Config | Method | JS | TVD stars | Minority lost | Pos. bias | Relevance | Diversity | p vs Random (JS) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = "%.3g" % r["js_vs_random_p"] if "js_vs_random_p" in r and not pd.isna(r.get("js_vs_random_p")) else "-"
        lines.append("| %s | %s | %.3f | %.3f | %.3f | %+.3f | %.3f | %.3f | %s |" % (
            r["config"], r["method"], r["js"], r["tvd_stars"], r["minority_lost"], r["pos_bias"],
            r["relevance"], r["diversity"], p))
    with open(args.out_dir + "/report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
