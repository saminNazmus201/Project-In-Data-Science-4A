# Author: William Degrer
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import core
from .selection_stats import case_metrics, holm, paired_test

PREPARED_FILE = "data/space/processed/space_prepared.json"
CANDIDATES_FILE = "data/space/processed/space_retrieved_reviews.json"
CACHE = "data/space/emb_cache/all-MiniLM-L6-v2.npz"
STARS_CACHE = "data/space/emb_cache/pred_stars.json"
STAR_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
USER_QUERY = "I want to find reviews about breakfast quality and food variety."
USER_HOTEL = "Hilton Miami Downtown"
K_FINAL = 5
METRICS = ["js", "tvd_stars", "minority_lost", "pos_bias", "relevance", "diversity"]


def predict_stars(texts_by_id):
    done = {}
    if os.path.exists(STARS_CACHE):
        with open(STARS_CACHE) as f:
            done = json.load(f)
    todo = [rid for rid in texts_by_id if rid not in done]
    if len(todo) > 0:
        from transformers import pipeline
        pipe = pipeline("text-classification", model=STAR_MODEL, top_k=None, truncation=True, max_length=512)
        for start in range(0, len(todo), 16):
            batch = todo[start:start + 16]
            res = pipe([texts_by_id[rid] for rid in batch], batch_size=16)
            for rid, r in zip(batch, res):
                stars = 0
                for x in r:
                    stars += int(x["label"][0]) * x["score"]
                done[rid] = stars
            if start % 320 == 0:
                print("  stars %d/%d" % (start, len(todo)), flush=True)
                with open(STARS_CACHE, "w") as f:
                    json.dump(done, f)
        with open(STARS_CACHE, "w") as f:
            json.dump(done, f)
    return done


def mean_row(name, rows):
    out = {"variant": name}
    for m in METRICS:
        out[m] = float(np.nanmean([r[m] for r in rows]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="results/improve")
    parser.add_argument("--n_random", type=int, default=500)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(PREPARED_FILE, encoding="utf-8") as f:
        hotels = json.load(f)
    with open(CANDIDATES_FILE, encoding="utf-8") as f:
        cases = json.load(f)

    all_reviews = []
    for h in hotels:
        for r in h["reviews"]:
            c = dict(r)
            c["review_id"] = str(r["review_id"])
            c["hotel_id"] = str(h["entity_id"])
            c["hotel_name"] = h["entity_name"]
            all_reviews.append(c)
    docs = np.load(CACHE)["docs"]
    vec = {}
    for i in range(len(all_reviews)):
        vec[all_reviews[i]["review_id"]] = docs[i]

    # ---------- part 1: lambda table on the 100 aspect cases (current code, penalty 2)
    rng = np.random.default_rng(0)
    random_rows = []
    lam_rows = {}
    lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for c in cases:
        cands = c["reviews"]
        emb = np.array([vec[str(r["review_id"])] for r in cands])
        rel = np.array([r["relevance_score"] for r in cands])
        sim = emb @ emb.T
        for lam in lams:
            idx = core.proportional(rel, sim, K_FINAL, lam=lam)
            lam_rows.setdefault(lam, []).append(case_metrics(idx, cands, emb))
        draws = []
        for _ in range(args.n_random):
            draws.append(case_metrics(list(rng.choice(len(cands), K_FINAL, replace=False)), cands, emb))
        row = {}
        for m in METRICS:
            vals = [d[m] for d in draws]
            row[m] = np.nan if all(np.isnan(v) for v in vals) else float(np.nanmean(vals))
        random_rows.append(row)

    lam_table = []
    for lam in lams:
        row = mean_row("lambda %.1f" % lam, lam_rows[lam])
        t = paired_test([r["js"] for r in lam_rows[lam]], [r["js"] for r in random_rows])
        row["js_vs_random_p"] = t["p"]
        lam_table.append(row)
    lam_table.append(mean_row("Random", random_rows))
    pd.DataFrame(lam_table).to_csv(args.out_dir + "/lambda_table.csv", index=False)

    # ---------- part 2: penalty and opinion signal
    texts_by_id = {}
    for c in cases:
        for r in c["reviews"]:
            texts_by_id[str(r["review_id"])] = r["text"]
    stars = predict_stars(texts_by_id)

    gold = []
    pred = []
    for c in cases:
        for r in c["reviews"]:
            gold.append(float(r["rating"]))
            pred.append(stars[str(r["review_id"])])
    corr = float(np.corrcoef(gold, pred)[0, 1])

    variants = {}
    for c in cases:
        cands = c["reviews"]
        K = len(cands)
        emb = np.array([vec[str(r["review_id"])] for r in cands])
        rel = np.array([r["relevance_score"] for r in cands])
        cos = emb @ emb.T
        ps = np.array([stars[str(r["review_id"])] for r in cands])
        gs = np.array([float(r["rating"]) for r in cands])
        # similarity in opinion, 1 when same stars and 0 when 1 vs 5 stars
        op_pred = 1 - np.abs(ps[:, None] - ps[None, :]) / 4
        op_gold = 1 - np.abs(gs[:, None] - gs[None, :]) / 4
        sims = {
            "cosine": cos,
            "cosine + predicted opinion": 0.5 * cos + 0.5 * op_pred,
            "predicted opinion": op_pred,
            "gold opinion (oracle)": op_gold,
        }
        for s_name in sims:
            for pen_name, pen in [["2", 2.0], ["K/k", K / K_FINAL]]:
                for lam in [0.5, 0.75, 1.0]:
                    idx = core.proportional(rel, sims[s_name], K_FINAL, lam=lam, penalty=pen)
                    name = "%s | penalty %s | lambda %.2f" % (s_name, pen_name, lam)
                    variants.setdefault(name, []).append(case_metrics(idx, cands, emb))
        variants.setdefault("Top-K", []).append(case_metrics(core.topk(rel, K_FINAL), cands, emb))
        variants.setdefault("MMR", []).append(case_metrics(core.mmr(rel, cos, K_FINAL), cands, emb))

    table = []
    tests = []
    for name in variants:
        row = mean_row(name, variants[name])
        t = paired_test([r["js"] for r in variants[name]], [r["js"] for r in random_rows])
        t2 = paired_test([r["js"] for r in variants[name]], [r["js"] for r in variants["Top-K"]])
        row["js_minus_random"] = t["mean_diff"]
        row["js_vs_random_p"] = t["p"]
        row["js_minus_topk"] = t2["mean_diff"]
        row["js_vs_topk_p"] = t2["p"]
        tests.append(t["p"])
        table.append(row)
    adj = holm(np.array(tests))
    for i in range(len(table)):
        table[i]["js_vs_random_p_holm"] = float(adj[i])
    table.append(mean_row("Random", random_rows))
    vdf = pd.DataFrame(table)
    vdf.to_csv(args.out_dir + "/variants.csv", index=False)

    # ---------- part 3: the user defined query, first the single case and then all 50 hotels
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)
    q = model.encode(USER_QUERY, normalize_embeddings=True)
    uq = {}
    single = {}
    rng = np.random.default_rng(1)
    for h in hotels:
        hid = str(h["entity_id"])
        idx_h = [i for i in range(len(all_reviews)) if all_reviews[i]["hotel_id"] == hid]
        sims_q = docs[idx_h] @ q
        order = sorted(range(len(idx_h)), key=lambda j: -sims_q[j])[:20]
        cands = []
        for j in order:
            c = dict(all_reviews[idx_h[j]])
            c["relevance_score"] = float(sims_q[j])
            cands.append(c)
        emb = np.array([vec[c["review_id"]] for c in cands])
        rel = np.array([c["relevance_score"] for c in cands])
        cos = emb @ emb.T
        K = len(cands)
        sel = {
            "Top-K": core.topk(rel, K_FINAL),
            "MMR": core.mmr(rel, cos, K_FINAL),
            "Proportional": core.proportional(rel, cos, K_FINAL),
            "Proportional (penalty K/k)": core.proportional(rel, cos, K_FINAL, penalty=K / K_FINAL),
        }
        for m in sel:
            met = case_metrics(sel[m], cands, emb)
            uq.setdefault(m, []).append(met)
            if h["entity_name"] == USER_HOTEL:
                single[m] = met
        draws = []
        for _ in range(args.n_random):
            draws.append(case_metrics(list(rng.choice(K, K_FINAL, replace=False)), cands, emb))
        row = {}
        for m in METRICS:
            vals = [d[m] for d in draws]
            row[m] = np.nan if all(np.isnan(v) for v in vals) else float(np.nanmean(vals))
        uq.setdefault("Random", []).append(row)

    uq_table = []
    for m in uq:
        row = mean_row(m, uq[m])
        if m != "Random":
            t = paired_test([r["js"] for r in uq[m]], [r["js"] for r in uq["Random"]])
            row["js_vs_random_p"] = t["p"]
        uq_table.append(row)
    pd.DataFrame(uq_table).to_csv(args.out_dir + "/user_query_all_hotels.csv", index=False)
    single_table = [dict({"variant": m}, **single[m]) for m in single]
    pd.DataFrame(single_table).to_csv(args.out_dir + "/user_query_single.csv", index=False)

    lines = ["# Lambda, penalty and opinion signal (SPACE, 100 aspect cases)", "",
             "## Lambda with the current code (cosine, penalty 2)", "",
             "| Variant | JS | TVD stars | Minority lost | Pos. bias | Relevance | Diversity | p vs Random (JS) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in lam_table:
        p = "%.3g" % r["js_vs_random_p"] if "js_vs_random_p" in r else "-"
        lines.append("| %s | %.3f | %.3f | %.3f | %+.3f | %.3f | %.3f | %s |" % (
            r["variant"], r["js"], r["tvd_stars"], r["minority_lost"], r["pos_bias"], r["relevance"], r["diversity"], p))
    lines += ["", "## Penalty and opinion signal", "",
              "Predicted stars is from %s on the review text (correlation with the real rating %.2f). "
              "The gold opinion rows uses the real rating in the similarity, this is only an upper bound "
              "and can not be used as a method." % (STAR_MODEL, corr), "",
              "| Variant | JS | Minority lost | Pos. bias | Relevance | Diversity | JS - Random | p (Holm) | JS - Top-K | p |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        if "js_minus_random" in r:
            lines.append("| %s | %.3f | %.3f | %+.3f | %.3f | %.3f | %+.3f | %.3g | %+.3f | %.3g |" % (
                r["variant"], r["js"], r["minority_lost"], r["pos_bias"], r["relevance"], r["diversity"],
                r["js_minus_random"], r["js_vs_random_p_holm"], r["js_minus_topk"], r["js_vs_topk_p"]))
        else:
            lines.append("| %s | %.3f | %.3f | %+.3f | %.3f | %.3f | - | - | - | - |" % (
                r["variant"], r["js"], r["minority_lost"], r["pos_bias"], r["relevance"], r["diversity"]))
    lines += ["", "## User defined query", "", "Query: \"%s\"" % USER_QUERY, "",
              "Single case (%s):" % USER_HOTEL, "", "| Method | JS | Relevance | Diversity |", "|---|---|---|---|"]
    for r in single_table:
        lines.append("| %s | %.4f | %.4f | %.4f |" % (r["variant"], r["js"], r["relevance"], r["diversity"]))
    lines += ["", "Same query on all 50 hotels:", "",
              "| Method | JS | Minority lost | Pos. bias | Relevance | Diversity | p vs Random (JS) |",
              "|---|---|---|---|---|---|---|"]
    for r in uq_table:
        p = "%.3g" % r["js_vs_random_p"] if "js_vs_random_p" in r else "-"
        lines.append("| %s | %.3f | %.3f | %+.3f | %.3f | %.3f | %s |" % (
            r["variant"], r["js"], r["minority_lost"], r["pos_bias"], r["relevance"], r["diversity"], p))
    with open(args.out_dir + "/report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
