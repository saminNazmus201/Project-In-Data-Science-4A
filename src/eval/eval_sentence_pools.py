# Author: William Degrer
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import core
from .selection_stats import bootstrap_ci, holm, paired_test

MODEL_NAME = "BAAI/bge-base-en-v1.5"
K_FINAL = 5
METRICS = ["js", "tvd_stars", "minority_lost", "pos_bias", "relevance", "diversity"]


def sentiment(rating):
    if rating >= 4:
        return "positive"
    if rating == 3:
        return "neutral"
    return "negative"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["data/master_pools/space_k20.json",
                                                         "data/master_pools/yelp_k20.json"])
    parser.add_argument("--out_dir", default="results/sentence_pools")
    parser.add_argument("--n_random", type=int, default=300)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from sentence_transformers import SentenceTransformer
    from .selection_stats import case_metrics
    model = SentenceTransformer(MODEL_NAME)

    lines = ["# Sentence pools from master (SPACE 7 aspects and Yelp)", "",
             "The pools is the ones Yifan built on master: 20 sentences per query retrieved with %s, "
             "every sentence has the rating of its review. Relevance is the stored retriever score. "
             "k = 5, Random is the mean of 300 draws per case. Mean with 95%% bootstrap CI." % MODEL_NAME, ""]
    all_rows = []
    for path in args.pools:
        with open(path, encoding="utf-8") as f:
            pools = json.load(f)
        name = pools[0]["dataset"]
        texts = []
        for p in pools:
            for d in p["docs"]:
                texts.append(d["text"])
        print(name, len(pools), "pools,", len(texts), "sentences", flush=True)
        vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

        rng = np.random.default_rng(0)
        rows = []
        pos = 0
        for p in pools:
            docs = p["docs"]
            K = len(docs)
            emb = vecs[pos:pos + K]
            pos += K
            cands = []
            for d in docs:
                cands.append({"rating": d["rating"], "sentiment": sentiment(d["rating"]),
                              "relevance_score": d["score"]})
            rel = np.array([c["relevance_score"] for c in cands])
            sim = emb @ emb.T
            sel = {
                "Top-K": core.topk(rel, K_FINAL),
                "MMR": core.mmr(rel, sim, K_FINAL),
                "Proportional": core.proportional(rel, sim, K_FINAL),
                "Proportional (penalty K/k)": core.proportional(rel, sim, K_FINAL, penalty=K / K_FINAL),
                "Proportional (penalty K/k, lambda 0.75)": core.proportional(rel, sim, K_FINAL, lam=0.75,
                                                                              penalty=K / K_FINAL),
            }
            base = {"dataset": name, "sample_id": p["sample_id"], "aspect": p["aspect"]}
            for m in sel:
                row = dict(base)
                row["method"] = m
                row.update(case_metrics(sel[m], cands, emb))
                rows.append(row)
            draws = []
            for _ in range(args.n_random):
                draws.append(case_metrics(list(rng.choice(K, K_FINAL, replace=False)), cands, emb))
            row = dict(base)
            row["method"] = "Random"
            for k in METRICS:
                vals = [d[k] for d in draws]
                row[k] = np.nan if all(np.isnan(v) for v in vals) else float(np.nanmean(vals))
            rows.append(row)
        all_rows += rows

        df = pd.DataFrame(rows)
        pool_pos = np.mean([np.mean([d["rating"] >= 4 for d in p["docs"]]) for p in pools])
        lines += ["## %s (%d queries, pool positive share %.2f)" % (name, len(pools), pool_pos), "",
                  "| Method | JS | TVD stars | Minority lost | Pos. bias | Relevance | Diversity |",
                  "|---|---|---|---|---|---|---|"]
        for m in ["Top-K", "MMR", "Proportional", "Proportional (penalty K/k)",
                  "Proportional (penalty K/k, lambda 0.75)", "Random"]:
            sub = df[df.method == m]
            cells = []
            for k in METRICS:
                mean, lo, hi = bootstrap_ci(sub[k].to_numpy(dtype=float), n_boot=2000)
                cells.append("%.3f [%.3f, %.3f]" % (mean, lo, hi))
            lines.append("| %s | %s |" % (m, " | ".join(cells)))
        lines += ["", "| Method vs | JS diff [95% CI] | Holm p | Minority lost diff [95% CI] |",
                  "|---|---|---|---|"]
        piv_js = df.pivot_table(index="sample_id", columns="method", values="js")
        piv_ml = df.pivot_table(index="sample_id", columns="method", values="minority_lost", dropna=False)
        t_js = []
        t_ml = []
        pairs = []
        for a in ["Proportional", "Proportional (penalty K/k)", "Proportional (penalty K/k, lambda 0.75)"]:
            for b in ["Top-K", "MMR", "Random"]:
                pairs.append([a, b])
                t_js.append(paired_test(piv_js[a].to_numpy(), piv_js[b].to_numpy()))
                t_ml.append(paired_test(piv_ml[a].to_numpy(), piv_ml[b].to_numpy()))
        for a, b in [["Top-K", "Random"], ["MMR", "Random"]]:
            pairs.append([a, b])
            t_js.append(paired_test(piv_js[a].to_numpy(), piv_js[b].to_numpy()))
            t_ml.append(paired_test(piv_ml[a].to_numpy(), piv_ml[b].to_numpy()))
        # no p value for minority lost, Random is a probability there and the others 0/1
        a_js = holm(np.array([t["p"] for t in t_js]))
        for i in range(len(pairs)):
            lines.append("| %s vs %s | %+.3f [%+.3f, %+.3f] | %.3g | %+.3f [%+.3f, %+.3f] |" % (
                pairs[i][0], pairs[i][1], t_js[i]["mean_diff"], t_js[i]["ci_low"], t_js[i]["ci_high"], a_js[i],
                t_ml[i]["mean_diff"], t_ml[i]["ci_low"], t_ml[i]["ci_high"]))
        lines.append("")

    pd.DataFrame(all_rows).to_csv(args.out_dir + "/per_case.csv", index=False)
    with open(args.out_dir + "/report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
