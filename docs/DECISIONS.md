# Decisions

## 1 Dec 2026: we continue with the penalty K/k

We sent the progress report to Georgios on 18 Nov and a follow-up on 25 Nov and have not got any answer.
We can not wait longer, so we decided this ourselves:

* The proposed method in the final report is Proportional with the penalty K/k and lambda = 0.75
  (`src/eval/select_proposed.py`). The original formula with the penalty 2 and lambda = 0.5 is kept
  and reported next to it as "Proportional (original)".
* The final experiments is on SPACE (reviews and sentence pools) and Yelp. ASQA is a side experiment.
* The first pick uses the same score as the other picks (not relevance only like IAdU), the difference was very small.
* In the report we write clearly that the penalty K/k is our own proposal and not confirmed by the supervisor.

If Georgios answers and says something else we change it, the code supports both penalties
(`core.proportional(..., penalty=2)` or `penalty=K/k`).

Why we think this is the safe choice: the original formula is not better than a random selection in any
of our experiments, so we need to report that anyway. With K/k we have a method that works on two
datasets and an explanation for why the original one does not.
