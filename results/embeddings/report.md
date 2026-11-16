# Embedding models for retrieval (SPACE, cleanliness + service)

100 hotel-aspect cases per model, top 20 reviews by cosine, k = 5. Diversity is always measured with MiniLM embeddings so it can be compared between models. Mean with 95% bootstrap CI.

## What we see

* No model makes Proportional significant better than Top-K, MMR or Random on the JS distance (all Holm p >= 0.29).
* The model changes the candidate pool a lot, only around half of the 20 reviews is the same as with MiniLM.
  bge, e5 and gte gives more positive pools (0.76-0.79) and mpnet more mixed pools (0.57).
* With the 512 token models no reviews is cut (MiniLM cuts 18.7%).
* The negative skew of Top-K that Proportional "fixed" with MiniLM is mostly gone with bge-base and e5 (-0.03 and 0.00).
  With these models Proportional instead gets a positive bias (+0.05) and loses the minority opinion more often than Random
  (bge-base 52% vs 32%). So the effect we saw before depends on MiniLM.
* mpnet gives the best numbers for Proportional (JS 0.225, minority lost 9%) but it is still not significant better than Random.
* Time on CPU for 5000 reviews: MiniLM 2.5 min, bge-small 5 min, mpnet/bge-base/e5/gte around 18 min.
* We dont have relevance labels so this does not say which model retrieve the most relevant reviews, only how the selection behaves.

Conclusion: changing the embedding model does not fix the method. The similarity still measures topic and not opinion,
so the next step is a opinion signal in the similarity. bge-small or mpnet is a good default retriever (no cut reviews, fast enough).

| Model | Reviews cut | Pool overlap with MiniLM | Pool positive share |
|---|---|---|---|
| all-MiniLM-L6-v2 | 18.7% | 100% | 0.703 |
| all-mpnet-base-v2 | 2.6% | 50% | 0.573 |
| bge-small-en-v1.5 | 0.0% | 51% | 0.765 |
| bge-base-en-v1.5 | 0.0% | 52% | 0.787 |
| e5-base-v2 | 0.0% | 52% | 0.789 |
| gte-base | 0.0% | 54% | 0.757 |

| Model | Method | JS | TVD stars | Minority lost | Pos. bias | Diversity |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | Top-K | 0.249 [0.225, 0.273] | 0.281 [0.257, 0.306] | 0.173 [0.102, 0.245] | -0.091 [-0.129, -0.054] | 0.400 [0.390, 0.410] |
| all-MiniLM-L6-v2 | MMR | 0.256 [0.230, 0.283] | 0.301 [0.276, 0.326] | 0.092 [0.041, 0.153] | -0.137 [-0.171, -0.101] | 0.490 [0.481, 0.498] |
| all-MiniLM-L6-v2 | Proportional | 0.230 [0.209, 0.253] | 0.251 [0.230, 0.273] | 0.235 [0.153, 0.316] | 0.009 [-0.024, 0.040] | 0.355 [0.347, 0.362] |
| all-MiniLM-L6-v2 | Random | 0.232 [0.222, 0.242] | 0.262 [0.253, 0.270] | 0.221 [0.179, 0.266] | 0.001 [-0.000, 0.003] | 0.409 [0.403, 0.415] |
| all-mpnet-base-v2 | Top-K | 0.250 [0.225, 0.275] | 0.298 [0.274, 0.324] | 0.061 [0.020, 0.111] | -0.126 [-0.164, -0.091] | 0.490 [0.480, 0.500] |
| all-mpnet-base-v2 | MMR | 0.233 [0.211, 0.256] | 0.284 [0.261, 0.309] | 0.020 [0.000, 0.051] | -0.101 [-0.129, -0.071] | 0.542 [0.532, 0.552] |
| all-mpnet-base-v2 | Proportional | 0.225 [0.203, 0.247] | 0.286 [0.266, 0.308] | 0.091 [0.040, 0.152] | -0.046 [-0.079, -0.015] | 0.452 [0.443, 0.462] |
| all-mpnet-base-v2 | Random | 0.241 [0.233, 0.249] | 0.279 [0.271, 0.288] | 0.119 [0.085, 0.155] | -0.001 [-0.003, 0.000] | 0.484 [0.477, 0.491] |
| bge-small-en-v1.5 | Top-K | 0.208 [0.186, 0.229] | 0.252 [0.230, 0.274] | 0.312 [0.215, 0.409] | -0.047 [-0.080, -0.015] | 0.455 [0.443, 0.467] |
| bge-small-en-v1.5 | MMR | 0.221 [0.199, 0.244] | 0.256 [0.232, 0.282] | 0.108 [0.054, 0.172] | -0.109 [-0.137, -0.082] | 0.510 [0.498, 0.520] |
| bge-small-en-v1.5 | Proportional | 0.204 [0.183, 0.225] | 0.223 [0.199, 0.246] | 0.398 [0.290, 0.495] | 0.021 [-0.006, 0.048] | 0.407 [0.397, 0.418] |
| bge-small-en-v1.5 | Random | 0.208 [0.195, 0.221] | 0.234 [0.225, 0.244] | 0.325 [0.274, 0.378] | -0.001 [-0.002, 0.001] | 0.443 [0.435, 0.451] |
| bge-base-en-v1.5 | Top-K | 0.225 [0.203, 0.247] | 0.272 [0.244, 0.301] | 0.323 [0.226, 0.419] | -0.025 [-0.060, 0.007] | 0.436 [0.426, 0.446] |
| bge-base-en-v1.5 | MMR | 0.216 [0.195, 0.238] | 0.252 [0.229, 0.276] | 0.129 [0.065, 0.194] | -0.103 [-0.136, -0.074] | 0.492 [0.480, 0.504] |
| bge-base-en-v1.5 | Proportional | 0.220 [0.199, 0.241] | 0.253 [0.229, 0.276] | 0.516 [0.419, 0.624] | 0.048 [0.023, 0.073] | 0.400 [0.391, 0.409] |
| bge-base-en-v1.5 | Random | 0.211 [0.197, 0.224] | 0.233 [0.225, 0.242] | 0.319 [0.273, 0.363] | 0.000 [-0.001, 0.002] | 0.435 [0.428, 0.441] |
| e5-base-v2 | Top-K | 0.230 [0.209, 0.251] | 0.244 [0.217, 0.270] | 0.409 [0.312, 0.505] | -0.003 [-0.031, 0.025] | 0.446 [0.434, 0.459] |
| e5-base-v2 | MMR | 0.221 [0.199, 0.242] | 0.232 [0.212, 0.252] | 0.172 [0.097, 0.258] | -0.073 [-0.103, -0.047] | 0.504 [0.492, 0.516] |
| e5-base-v2 | Proportional | 0.218 [0.199, 0.238] | 0.221 [0.201, 0.241] | 0.473 [0.366, 0.570] | 0.049 [0.024, 0.071] | 0.410 [0.398, 0.422] |
| e5-base-v2 | Random | 0.216 [0.202, 0.229] | 0.239 [0.229, 0.250] | 0.333 [0.285, 0.382] | -0.000 [-0.002, 0.001] | 0.447 [0.440, 0.454] |
| gte-base | Top-K | 0.237 [0.215, 0.259] | 0.258 [0.234, 0.283] | 0.358 [0.274, 0.453] | -0.033 [-0.070, 0.000] | 0.447 [0.437, 0.457] |
| gte-base | MMR | 0.228 [0.208, 0.248] | 0.256 [0.234, 0.277] | 0.179 [0.105, 0.263] | -0.085 [-0.118, -0.055] | 0.500 [0.489, 0.511] |
| gte-base | Proportional | 0.237 [0.218, 0.256] | 0.232 [0.211, 0.253] | 0.432 [0.337, 0.526] | 0.035 [0.006, 0.062] | 0.417 [0.407, 0.427] |
| gte-base | Random | 0.224 [0.211, 0.236] | 0.243 [0.234, 0.253] | 0.291 [0.244, 0.338] | -0.000 [-0.001, 0.001] | 0.445 [0.439, 0.452] |

## Proportional minus other method, JS distance (paired, Holm over the 3 tests per model)

| Model | vs | Mean diff [95% CI] | Holm p |
|---|---|---|---|
| all-MiniLM-L6-v2 | Top-K | -0.018 [-0.043, +0.005] | 0.293 |
| all-MiniLM-L6-v2 | MMR | -0.026 [-0.056, +0.004] | 0.293 |
| all-MiniLM-L6-v2 | Random | -0.002 [-0.020, +0.017] | 0.584 |
| all-mpnet-base-v2 | Top-K | -0.025 [-0.053, +0.003] | 0.29 |
| all-mpnet-base-v2 | MMR | -0.008 [-0.037, +0.020] | 0.641 |
| all-mpnet-base-v2 | Random | -0.016 [-0.037, +0.005] | 0.29 |
| bge-small-en-v1.5 | Top-K | -0.004 [-0.025, +0.018] | 1 |
| bge-small-en-v1.5 | MMR | -0.017 [-0.041, +0.008] | 0.652 |
| bge-small-en-v1.5 | Random | -0.004 [-0.021, +0.014] | 1 |
| bge-base-en-v1.5 | Top-K | -0.005 [-0.027, +0.017] | 0.774 |
| bge-base-en-v1.5 | MMR | +0.004 [-0.021, +0.028] | 0.667 |
| bge-base-en-v1.5 | Random | +0.009 [-0.007, +0.026] | 0.667 |
| e5-base-v2 | Top-K | -0.011 [-0.030, +0.007] | 0.804 |
| e5-base-v2 | MMR | -0.003 [-0.026, +0.020] | 0.95 |
| e5-base-v2 | Random | +0.003 [-0.011, +0.016] | 0.95 |
| gte-base | Top-K | +0.000 [-0.016, +0.017] | 0.934 |
| gte-base | MMR | +0.009 [-0.011, +0.029] | 0.401 |
| gte-base | Random | +0.013 [-0.003, +0.030] | 0.339 |
