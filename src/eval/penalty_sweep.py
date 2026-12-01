# Author: William Degrer
import json
import os

import numpy as np
import pandas as pd

from . import core
from .selection_stats import js_from_counts, paired_test, sent_counts

PREPARED_FILE = "data/space/processed/space_prepared.json"
CANDIDATES_FILE = "data/space/processed/space_retrieved_reviews.json"
SPACE_CACHE = "data/space/emb_cache/all-MiniLM-L6-v2.npz"
YELP_POOLS = "data/master_pools/yelp_k20.json"
YELP_CACHE = "data/master_pools/yelp_emb.npy"
OUT_DIR = "results/improve"
KS = [3, 4, 5, 10]
PENALTIES = [1, 2, 3, 4, 5, 6, 8, 10]
LAM = 0.75
N_RANDOM = 300


def sentiment(rating):
    if rating >= 4:
        return "positive"
    if rating == 3:
        return "neutral"
    return "negative"


def load_space():
    with open(PREPARED_FILE, encoding="utf-8") as f:
        hotels = json.load(f)
    with open(CANDIDATES_FILE, encoding="utf-8") as f:
        cases = json.load(f)
    docs = np.load(SPACE_CACHE)["docs"]
    vec = {}
    n = 0
    for h in hotels:
        for r in h["reviews"]:
            vec[str(r["review_id"])] = docs[n]
            n += 1
    out = []
    for c in cases:
        cands = c["reviews"]
        emb = np.array([vec[str(r["review_id"])] for r in cands])
        rel = np.array([r["relevance_score"] for r in cands])
        out.append([cands, rel, emb @ emb.T])
    return out


def load_yelp():
    with open(YELP_POOLS, encoding="utf-8") as f:
        pools = json.load(f)
    if os.path.exists(YELP_CACHE):
        vecs = np.load(YELP_CACHE)
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("BAAI/bge-base-en-v1.5")
        texts = []
        for p in pools:
            for d in p["docs"]:
                texts.append(d["text"])
        vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.save(YELP_CACHE, vecs)
    out = []
    pos = 0
    for p in pools:
        K = len(p["docs"])
        emb = vecs[pos:pos + K]
        pos += K
        cands = []
        for d in p["docs"]:
            cands.append({"sentiment": sentiment(d["rating"])})
        rel = np.array([d["score"] for d in p["docs"]])
        out.append([cands, rel, emb @ emb.T])
    return out


def js_of(idx, cands):
    sel = []
    for i in idx:
        sel.append(cands[i])
    return js_from_counts(sent_counts(sel), sent_counts(cands))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for name, data in [["SPACE reviews", load_space()], ["Yelp sentences", load_yelp()]]:
        print(name, len(data), "cases", flush=True)
        for k in KS:
            rand = []
            for cands, rel, sim in data:
                K = len(cands)
                vals = []
                for _ in range(N_RANDOM):
                    vals.append(js_of(list(rng.choice(K, min(k, K), replace=False)), cands))
                rand.append(np.mean(vals))
            rand = np.array(rand)
            rows.append({"data": name, "k": k, "variant": "Random", "js": rand.mean(), "diff": 0, "p": np.nan})
            todo = []
            for c in PENALTIES:
                todo.append(["penalty %g" % c, c, "hpf"])
            todo.append(["penalty K/k", None, "hpf"])
            todo.append(["penalty K/k, first pick on relevance", None, "relevance"])
            for label, c, first in todo:
                js = []
                for cands, rel, sim in data:
                    K = len(cands)
                    pen = c
                    if pen is None:
                        pen = K / k
                    js.append(js_of(core.proportional(rel, sim, k, lam=LAM, penalty=pen, first=first), cands))
                js = np.array(js)
                t = paired_test(js, rand)
                rows.append({"data": name, "k": k, "variant": label, "js": js.mean(),
                             "diff": t["mean_diff"], "p": t["p"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR + "/penalty_sweep.csv", index=False)

    lines = ["# Which penalty is best for different k (lambda = %.2f, K = 20)" % LAM, "",
             "JS distance to the pool, mean over the cases. Random is the mean of %d draws per case. "
             "p is a Wilcoxon test against Random for that k, not corrected. "
             "If the idea behind K/k is right the best penalty should move with k: "
             "K/k is 6.7 for k = 3, 5 for k = 4, 4 for k = 5 and 2 for k = 10." % N_RANDOM, ""]
    for name in df["data"].unique():
        lines += ["## " + name, "", "| Variant | " + " | ".join(["k = %d" % k for k in KS]) + " |",
                  "|---|" + "---|" * len(KS)]
        sub = df[df["data"] == name]
        for v in sub["variant"].unique():
            cells = []
            for k in KS:
                r = sub[(sub["variant"] == v) & (sub["k"] == k)].iloc[0]
                if v == "Random":
                    cells.append("%.3f" % r["js"])
                else:
                    cells.append("%.3f (p = %.3g)" % (r["js"], r["p"]))
            lines.append("| %s | %s |" % (v, " | ".join(cells)))
        lines.append("")
    with open(OUT_DIR + "/penalty_sweep.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
