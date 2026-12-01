# Evaluation (William)

Everything is run from the repo root, after the SPACE pipeline in `src/space/`.

## 0. Setup

```bash
pip install -r requirements.txt
mkdir -p data/space
curl -L -o data/space/space_summ.json https://raw.githubusercontent.com/stangelid/qt/main/data/json/space_summ.json
```

## 1. SPACE pipeline (Nazmus code, not changed)

```bash
python -m src.space.prepare_dataset
python -m src.space.embed_reviews
python -m src.space.retrieve_reviews
python -m src.space.top_k
python -m src.space.mmr
python -m src.space.proportional
python -m src.space.evaluate_selection
```

## 2. Unit tests

```bash
python -m pytest -q          # 26 tests, no model download needed
```

The tests checks the hand example (K = 4, k = 2), that the greedy score is the same as the exact gain of HPF(R),
that lambda = 0 gives Top-K and that greedy is within 10% of the brute force optimum. They also check that the
selectors in `src/space/` picks the same reviews as our own versions in `src/eval/core.py`, that they return k
unique reviews, is deterministic, dont use the ratings and works when the pool is smaller then k. Last the metrics
(JS is 0 and 1 in the extreme cases, the oracle is a lower bound, minority loss).

## 3. Selection level statistics (Random, oracle, ablation)

```bash
python -m src.eval.selection_stats
# results/eval/report.md, summary.csv, paired_tests.csv, per_case.csv, ablation_proportional.csv
```

## 4. Summaries and evaluation of the answers

```bash
# CPU, around 3 h for 500 summaries. This model cites in less than half of the summaries
python -m src.eval.generate_summaries --model Qwen/Qwen2.5-1.5B-Instruct
# GPU / Colab, the model we freezed in the project plan, see notebooks/colab_summaries.ipynb
python -m src.eval.generate_summaries --model Qwen/Qwen2.5-3B-Instruct

python -m src.eval.summary_eval --input results/eval/summaries_Qwen2.5-1.5B-Instruct.json
# results/eval/summary_report_<model>.md, summary_per_item_<model>.csv, summary_paired_tests_<model>.csv
```

Metrics: if the summary has citations and if they are valid, NLI support on sentence level (cross-encoder/nli-deberta-v3-small),
citation precision, polarity gap to the pool and to the evidence (cardiffnlp/twitter-roberta-base-sentiment-latest),
if a complaint is mentioned, minority loss and ROUGE-L against the SPACE reference summaries.

### Result (Qwen2.5-1.5B on CPU, 100 cases x 5 methods, 1 Dec 2026)

See `results/eval/summary_report_Qwen2.5-1.5B-Instruct.md`. The first pilot from 8 Nov had 87 cases and four methods,
this run has all 100 cases and also the proposed method.

* Polarity gap to the pool: Proportional K/k 0.252, Proportional 0.278, Random 0.286, Top-K 0.342, MMR 0.396.
  Proportional K/k is significant closer to the pool than Top-K (-0.091, Holm p = 0.016) and MMR (-0.145, p < 0.001),
  but not than Random (-0.034, p = 0.55). The original Proportional is only significant against MMR (p = 0.002).
* NLI support, supported sentences, citation precision, minority loss and ROUGE-L: no significant differences.
* Contradicted sentences: Proportional K/k 0.482 against MMR 0.381 (Holm p = 0.013). Mixed evidence gives more
  sentences that some review disagree with.
* The 1.5B model only cites in 35 to 46% of the summaries so citation precision is based on few cases. We should use Qwen2.5-3B on Colab.

Note about the NLI numbers: the model writes sentences like "Guests generally praise the cleanliness and the staff"
that combine many reviews, and no single review sentence entails that. On 25 summaries only 7% of the sentences
was entailed, both with a sentence and with a whole review as premise. So the NLI support (around 0.1) is a floor and
can not separate the methods. Better options is to split the summary sentences into smaller claims, or a LLM judge
that we check on 50 sentences we label by hand. We did not do this.

## 5. User study

```bash
python -m src.eval.build_user_study --summaries results/eval/summaries_Qwen2.5-3B-Instruct.json
# send results/user_study/user_study.html to 5-10 evaluators, keep key.json private
# put their csv files in results/user_study/answers/ and run
python -m src.eval.analyze_user_study --key results/user_study/key.json --answers results/user_study/answers/*.csv
```

10 hotel-aspect cases (5 cleanliness, 5 service, different hotels). Top-K, MMR and Proportional is shown as
A/B/C in random order for every case and gets a score 1-10 for representativeness, informativeness and trust.
Analysis: mean with bootstrap CI, Friedman test and Wilcoxon with Holm correction (Proportional vs the other ones).

## 6. More experiments (lambda, penalty, opinion signal, embeddings, reranking, Yelp)

```bash
python -m src.eval.compare_embeddings      # results/embeddings/report.md, 6 embedding models
python -m src.eval.improve_proportional    # results/improve/report.md, lambda table, penalty K/k, opinion signal, user query
python -m src.eval.rerank                  # results/rerank/report.md, cross encoder reranking
mkdir -p data/master_pools
git show origin/master:pools/space_k20.json > data/master_pools/space_k20.json
git show origin/master:pools/yelp_k20.json > data/master_pools/yelp_k20.json
python -m src.eval.eval_sentence_pools     # results/sentence_pools/report.md, SPACE 350 queries and Yelp 500 queries
python -m src.eval.penalty_sweep           # results/improve/penalty_sweep.md, penalty 1 to 10 for k = 3, 4, 5 and 10
```

The report to the supervisor is in `docs/report/work_so_far.tex` (build with `pdflatex work_so_far.tex` two times).

## 7. Proposed method, final summaries and the final report (1 Dec)

```bash
python -m src.eval.select_proposed         # data/space/processed/space_proportional_kk_results.json (penalty K/k, lambda 0.75)
python -m src.eval.generate_summaries --model Qwen/Qwen2.5-1.5B-Instruct   # 100 cases x 5 methods, continues where it stopped
python -m src.eval.summary_eval --input results/eval/summaries_Qwen2.5-1.5B-Instruct.json --redo
python -m src.eval.build_user_study --summaries results/eval/summaries_Qwen2.5-1.5B-Instruct.json
python -m src.eval.make_figures            # docs/final_report/fig_lambda.pdf
cd docs/final_report && pdflatex report.tex && pdflatex report.tex
```

The faithfulness is now measured on sentence level like SummaC: every summary sentence is compared with every
sentence in the five selected reviews and the highest entailment probability is used. The numbers is still low,
see the note in section 4.

The user study now compares Top-K, MMR and Proportional K/k (the proposed method).
For the final numbers run `notebooks/colab_summaries.ipynb` on a GPU, it uses Qwen2.5-3B.

## 8. Meeting with Georgios (4 Dec)

`docs/meeting/meeting_brief.pdf` is the brief for the meeting: the questions we need answers to, what we have done,
the derivation of the penalty K/k, where the method does not help, and our assumptions and decisions.
Build it with `cd docs/meeting && pdflatex meeting_brief.tex && pdflatex meeting_brief.tex`.

The penalty sweep (`results/improve/penalty_sweep.md`) is new for the meeting. The penalties 1 and 2 are never better
than Random for k = 3, 4 and 5, and for k = 10 (K/k = 2) the original penalty works on Yelp. K/k is not a sharp optimum.
