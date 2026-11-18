# Reranking with a cross encoder (SPACE, 100 aspect cases)

First stage: top 50 with MiniLM cosine. Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2, keeps the top 20 as candidate pool. The pool overlap with the cosine top 20 is 57% on average. Relevance in the reranked config is the reranker score, min-max scaled inside the pool (so the relevance column is not comparable between configs).

| Config | Method | JS | TVD stars | Minority lost | Pos. bias | Relevance | Diversity | p vs Random (JS) |
|---|---|---|---|---|---|---|---|---|
| cosine (current) | Top-K | 0.249 | 0.281 | 0.173 | -0.091 | 0.539 | 0.400 | 0.422 |
| cosine (current) | MMR | 0.256 | 0.302 | 0.092 | -0.137 | 0.514 | 0.490 | 0.121 |
| cosine (current) | Proportional | 0.230 | 0.250 | 0.235 | +0.009 | 0.529 | 0.355 | 0.546 |
| cosine (current) | Proportional (penalty K/k) | 0.223 | 0.254 | 0.184 | -0.025 | 0.532 | 0.388 | 0.322 |
| cosine (current) | Proportional (penalty K/k, lambda 0.75) | 0.200 | 0.238 | 0.184 | +0.001 | 0.516 | 0.373 | 0.000442 |
| cosine (current) | Random | 0.232 | 0.261 | 0.217 | -0.001 | 0.479 | 0.409 | - |
| cosine, relevance min-max | Top-K | 0.249 | 0.281 | 0.173 | -0.091 | 0.711 | 0.400 | 0.422 |
| cosine, relevance min-max | MMR | 0.245 | 0.284 | 0.163 | -0.093 | 0.704 | 0.415 | 0.475 |
| cosine, relevance min-max | Proportional | 0.244 | 0.275 | 0.194 | -0.071 | 0.708 | 0.393 | 0.527 |
| cosine, relevance min-max | Proportional (penalty K/k) | 0.242 | 0.269 | 0.194 | -0.067 | 0.708 | 0.400 | 0.716 |
| cosine, relevance min-max | Proportional (penalty K/k, lambda 0.75) | 0.234 | 0.262 | 0.204 | -0.045 | 0.699 | 0.395 | 0.74 |
| cosine, relevance min-max | Random | 0.232 | 0.261 | 0.217 | -0.001 | 0.320 | 0.409 | - |
| reranked, relevance min-max | Top-K | 0.215 | 0.239 | 0.323 | -0.011 | 0.755 | 0.405 | 0.818 |
| reranked, relevance min-max | MMR | 0.214 | 0.241 | 0.281 | -0.029 | 0.746 | 0.431 | 0.688 |
| reranked, relevance min-max | Proportional | 0.212 | 0.238 | 0.385 | +0.011 | 0.753 | 0.393 | 0.527 |
| reranked, relevance min-max | Proportional (penalty K/k) | 0.209 | 0.233 | 0.375 | +0.007 | 0.754 | 0.406 | 0.331 |
| reranked, relevance min-max | Proportional (penalty K/k, lambda 0.75) | 0.206 | 0.222 | 0.354 | +0.003 | 0.744 | 0.407 | 0.215 |
| reranked, relevance min-max | Random | 0.216 | 0.238 | 0.342 | +0.000 | 0.366 | 0.404 | - |
