# Author: William Degrer
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from . import core
from .selection_stats import bootstrap_ci, case_metrics, holm, paired_test

PREPARED_FILE = "data/space/processed/space_prepared.json"
ASPECT_QUERIES = {
    "cleanliness": "hotel room cleanliness and bathroom hygiene",
    "service": "hotel staff service friendliness and responsiveness",
}
TOP_K = 20
K_FINAL = 5
DIV_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# name, query prefix, passage prefix
MODELS = [
    ["sentence-transformers/all-MiniLM-L6-v2", "", ""],
    ["sentence-transformers/all-mpnet-base-v2", "", ""],
    ["BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""],
    ["BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", ""],
    ["intfloat/e5-base-v2", "query: ", "passage: "],
    ["thenlper/gte-base", "", ""],
]
METRICS = ["js", "tvd_stars", "minority_lost", "pos_bias", "diversity"]


def short(name):
    return name.split("/")[-1]


def encode_all(name, q_prefix, p_prefix, texts, queries, cache_dir):
    from sentence_transformers import SentenceTransformer
    path = os.path.join(cache_dir, short(name) + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["docs"], d["queries"], float(d["truncated"])
    model = SentenceTransformer(name)
    model.max_seq_length = min(512, model.tokenizer.model_max_length)
    truncated = 0
    for t in texts:
        if len(model.tokenizer(p_prefix + t)["input_ids"]) > model.max_seq_length:
            truncated += 1
    truncated = truncated / len(texts)
    t0 = time.time()
    docs = model.encode([p_prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
                        show_progress_bar=False)
    qs = model.encode([q_prefix + q for q in queries], normalize_embeddings=True)
    print("  encoded in %.0fs, max_seq_length %d, truncated %.1f%%" % (
        time.time() - t0, model.max_seq_length, 100 * truncated), flush=True)
    np.savez(path, docs=docs, queries=qs, truncated=truncated)
    return docs, qs, truncated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="results/embeddings")
    parser.add_argument("--cache_dir", default="data/space/emb_cache")
    parser.add_argument("--n_random", type=int, default=500)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    with open(PREPARED_FILE, encoding="utf-8") as f:
        hotels = json.load(f)
    reviews = []
    for h in hotels:
        for r in h["reviews"]:
            reviews.append({"hotel_id": str(h["entity_id"]), "hotel_name": h["entity_name"],
                            "review_id": str(r["review_id"]), "text": r["text"],
                            "rating": r["rating"], "sentiment": r["sentiment"]})
    texts = [r["text"] for r in reviews]
    aspects = list(ASPECT_QUERIES.keys())
    queries = [ASPECT_QUERIES[a] for a in aspects]

    # same embeddings for diversity in every model so it can be compared
    print("diversity model", DIV_MODEL, flush=True)
    div_emb, _, _ = encode_all(DIV_MODEL, "", "", texts, queries, args.cache_dir)

    rows = []
    pools = {}
    info = []
    for name, qp, pp in MODELS:
        print(name, flush=True)
        docs, qs, truncated = encode_all(name, qp, pp, texts, queries, args.cache_dir)
        info.append({"model": short(name), "truncated": truncated})
        rng = np.random.default_rng(0)
        for h in hotels:
            hid = str(h["entity_id"])
            idx_h = [i for i in range(len(reviews)) if reviews[i]["hotel_id"] == hid]
            for a_i, aspect in enumerate(aspects):
                sims = docs[idx_h] @ qs[a_i]
                order = sorted(range(len(idx_h)), key=lambda j: -sims[j])[:TOP_K]
                pool = [idx_h[j] for j in order]
                pools[(short(name), hid, aspect)] = pool
                cands = []
                for i in pool:
                    c = dict(reviews[i])
                    c["relevance_score"] = float(docs[i] @ qs[a_i])
                    cands.append(c)
                rel = np.array([c["relevance_score"] for c in cands])
                E = docs[pool]
                sim = E @ E.T
                D = div_emb[pool]
                sel = {
                    "Top-K": core.topk(rel, K_FINAL),
                    "MMR": core.mmr(rel, sim, K_FINAL),
                    "Proportional": core.proportional(rel, sim, K_FINAL),
                }
                base = {"model": short(name), "hotel_id": hid, "aspect": aspect,
                        "pool_pos": sum(1 for c in cands if c["sentiment"] == "positive") / len(cands)}
                for m in sel:
                    row = dict(base)
                    row["method"] = m
                    row.update(case_metrics(sel[m], cands, D))
                    rows.append(row)
                draws = []
                for _ in range(args.n_random):
                    draws.append(case_metrics(list(rng.choice(len(cands), K_FINAL, replace=False)), cands, D))
                row = dict(base)
                row["method"] = "Random"
                for k in METRICS:
                    vals = [d[k] for d in draws]
                    row[k] = np.nan if all(np.isnan(v) for v in vals) else float(np.nanmean(vals))
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir + "/per_case.csv", index=False)

    # how much the candidate pool changes compared to MiniLM
    overlap = {}
    for name, _, _ in MODELS:
        vals = []
        for h in hotels:
            for aspect in aspects:
                a = set(pools[(short(name), str(h["entity_id"]), aspect)])
                b = set(pools[(short(MODELS[0][0]), str(h["entity_id"]), aspect)])
                vals.append(len(a & b) / TOP_K)
        overlap[short(name)] = float(np.mean(vals))

    lines = ["# Embedding models for retrieval (SPACE, cleanliness + service)", "",
             "100 hotel-aspect cases per model, top 20 reviews by cosine, k = 5. Diversity is always "
             "measured with MiniLM embeddings so it can be compared between models. "
             "Mean with 95% bootstrap CI.", "",
             "| Model | Reviews cut | Pool overlap with MiniLM | Pool positive share |",
             "|---|---|---|---|"]
    for name, _, _ in MODELS:
        s = short(name)
        tr = [i["truncated"] for i in info if i["model"] == s][0]
        pp = df[(df.model == s) & (df.method == "Top-K")]["pool_pos"].mean()
        lines.append("| %s | %.1f%% | %.0f%% | %.3f |" % (s, 100 * tr, 100 * overlap[s], pp))
    lines.append("")
    lines.append("| Model | Method | JS | TVD stars | Minority lost | Pos. bias | Diversity |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, _, _ in MODELS:
        s = short(name)
        for m in ["Top-K", "MMR", "Proportional", "Random"]:
            sub = df[(df.model == s) & (df.method == m)]
            cells = []
            for k in METRICS:
                mean, lo, hi = bootstrap_ci(sub[k].to_numpy(dtype=float), n_boot=2000)
                cells.append("%.3f [%.3f, %.3f]" % (mean, lo, hi))
            lines.append("| %s | %s | %s |" % (s, m, " | ".join(cells)))
    lines.append("")
    lines.append("## Proportional minus other method, JS distance (paired, Holm over the 3 tests per model)")
    lines.append("")
    lines.append("| Model | vs | Mean diff [95% CI] | Holm p |")
    lines.append("|---|---|---|---|")
    tests = []
    for name, _, _ in MODELS:
        s = short(name)
        piv = df[df.model == s].pivot_table(index=["hotel_id", "aspect"], columns="method", values="js")
        block = []
        for b in ["Top-K", "MMR", "Random"]:
            t = paired_test(piv["Proportional"].to_numpy(), piv[b].to_numpy())
            t.update({"model": s, "b": b})
            block.append(t)
        adj = holm(np.array([t["p"] for t in block]))
        for i in range(len(block)):
            block[i]["p_holm"] = float(adj[i])
            t = block[i]
            lines.append("| %s | %s | %+.3f [%+.3f, %+.3f] | %.3g |" % (
                s, t["b"], t["mean_diff"], t["ci_low"], t["ci_high"], t["p_holm"]))
        tests += block
    pd.DataFrame(tests).to_csv(args.out_dir + "/paired_tests_js.csv", index=False)

    with open(args.out_dir + "/report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
