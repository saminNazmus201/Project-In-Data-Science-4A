# Proportional Evidence Selection for RAG (Group 4A)

Project in Data Science, Uppsala University, autumn 2026.
MD Nazmus Sadat Samin, Yifan Deng, William Degrer. Supervisor: Georgios Fakas.

We test if the proportionality method from spatial keyword search (Kalamatianos, Fakas and Mamoulis, SIGMOD 2021)
can be used to select the evidence in a RAG system for user reviews, and compare it with Top-K, MMR and a random selection.

## Who wrote what

| Part | Files | Author |
|---|---|---|
| ASQA corpus, chunking, index, Top-K / MMR / Proportional on ASQA | `src/*.py`, `src/retrieval/`, `src/selection/`, `src/evaluation/` | Nazmus |
| SPACE review pipeline (prepare, embed, retrieve, Top-K, MMR, Proportional, first evaluation, user query) | `src/space/` | Nazmus |
| SPACE and Yelp sentence pools, baselines and generation setup | branch `master` (`src/`, `scripts/`, `pools/`) | Yifan |
| Evaluation, statistics, unit tests, penalty K/k, embedding and reranking experiments, summaries and their evaluation, user study | `src/eval/`, `tests/`, `results/`, `notebooks/`, `docs/` | William |

Every file in `src/eval/` and `tests/` has the author in the first line.

## Setup

```bash
pip install -r requirements.txt
mkdir -p data/space
curl -L -o data/space/space_summ.json https://raw.githubusercontent.com/stangelid/qt/main/data/json/space_summ.json
```

The SPACE pipeline needs ChromaDB 0.3.23 (old API) and `pydantic<2`, this is in `requirements.txt`.

## How to run

All commands is run from the repo root. The full list with explanations is in `docs/EVALUATION.md`.

```bash
# 1. SPACE pipeline
for s in prepare_dataset embed_reviews retrieve_reviews top_k mmr proportional evaluate_selection; do python -m src.space.$s; done

# 2. proposed method (penalty K/k) and the tests
python -m src.eval.select_proposed
python -m pytest -q

# 3. evaluation of the selection
python -m src.eval.selection_stats
python -m src.eval.improve_proportional
python -m src.eval.compare_embeddings
python -m src.eval.rerank
python -m src.eval.eval_sentence_pools
python -m src.eval.penalty_sweep

# 4. summaries and their evaluation (GPU: notebooks/colab_summaries.ipynb)
python -m src.eval.generate_summaries --model Qwen/Qwen2.5-1.5B-Instruct
python -m src.eval.summary_eval --input results/eval/summaries_Qwen2.5-1.5B-Instruct.json --redo
```

## Results

* `results/eval/report.md`: the three original methods against Random with confidence intervals and tests
* `results/improve/report.md`: lambda, the penalty K/k and the opinion signal
* `results/improve/penalty_sweep.md`: which penalty is needed for different k
* `results/embeddings/report.md`, `results/rerank/report.md`: other embedding models and reranking
* `results/sentence_pools/report.md`: SPACE with 7 aspects and Yelp
* `results/eval/summary_report_*.md`: the generated summaries
* `docs/report/work_so_far.pdf`: progress report to the supervisor (18 Nov)
* `docs/final_report/`: the final report in IEEE format
* `docs/meeting/meeting_brief.pdf`: brief for the meeting with the supervisor (4 Dec)
* `docs/DECISIONS.md`: decisions we made and why
