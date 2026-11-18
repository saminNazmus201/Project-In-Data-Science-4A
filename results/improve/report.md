# Lambda, penalty and opinion signal (SPACE, 100 aspect cases)

## Lambda with the current code (cosine, penalty 2)

| Variant | JS | TVD stars | Minority lost | Pos. bias | Relevance | Diversity | p vs Random (JS) |
|---|---|---|---|---|---|---|---|
| lambda 0.0 | 0.249 | 0.280 | 0.173 | -0.091 | 0.539 | 0.400 | 0.43 |
| lambda 0.1 | 0.241 | 0.272 | 0.184 | -0.075 | 0.539 | 0.394 | 0.987 |
| lambda 0.2 | 0.246 | 0.274 | 0.214 | -0.049 | 0.538 | 0.385 | 0.516 |
| lambda 0.3 | 0.244 | 0.261 | 0.255 | -0.023 | 0.536 | 0.376 | 0.659 |
| lambda 0.4 | 0.237 | 0.258 | 0.235 | -0.007 | 0.533 | 0.366 | 0.703 |
| lambda 0.5 | 0.230 | 0.251 | 0.235 | +0.007 | 0.529 | 0.354 | 0.606 |
| lambda 0.6 | 0.238 | 0.253 | 0.255 | +0.023 | 0.522 | 0.341 | 0.754 |
| lambda 0.7 | 0.230 | 0.247 | 0.286 | +0.047 | 0.514 | 0.330 | 0.701 |
| lambda 0.8 | 0.232 | 0.240 | 0.306 | +0.075 | 0.502 | 0.321 | 0.651 |
| lambda 0.9 | 0.229 | 0.241 | 0.316 | +0.083 | 0.493 | 0.315 | 0.402 |
| lambda 1.0 | 0.242 | 0.252 | 0.357 | +0.103 | 0.485 | 0.311 | 0.644 |
| Random | 0.232 | 0.261 | 0.222 | +0.001 | 0.479 | 0.409 | - |

## Penalty and opinion signal

Predicted stars is from nlptown/bert-base-multilingual-uncased-sentiment on the review text (correlation with the real rating 0.79). The gold opinion rows uses the real rating in the similarity, this is only an upper bound and can not be used as a method.

| Variant | JS | Minority lost | Pos. bias | Relevance | Diversity | JS - Random | p (Holm) | JS - Top-K | p |
|---|---|---|---|---|---|---|---|---|---|
| cosine | penalty 2 | lambda 0.50 | 0.230 | 0.235 | +0.007 | 0.529 | 0.354 | -0.002 | 1 | -0.019 | 0.173 |
| cosine | penalty 2 | lambda 0.75 | 0.228 | 0.286 | +0.053 | 0.508 | 0.325 | -0.005 | 1 | -0.021 | 0.231 |
| cosine | penalty 2 | lambda 1.00 | 0.242 | 0.357 | +0.103 | 0.485 | 0.311 | +0.010 | 1 | -0.007 | 0.869 |
| cosine | penalty K/k | lambda 0.50 | 0.226 | 0.184 | -0.027 | 0.532 | 0.386 | -0.007 | 1 | -0.023 | 0.0454 |
| cosine | penalty K/k | lambda 0.75 | 0.200 | 0.184 | -0.001 | 0.516 | 0.374 | -0.033 | 0.00763 | -0.049 | 0.000357 |
| cosine | penalty K/k | lambda 1.00 | 0.197 | 0.235 | +0.041 | 0.489 | 0.369 | -0.035 | 0.00619 | -0.052 | 0.00234 |
| cosine + predicted opinion | penalty 2 | lambda 0.50 | 0.227 | 0.276 | +0.025 | 0.531 | 0.366 | -0.005 | 1 | -0.021 | 0.0483 |
| cosine + predicted opinion | penalty 2 | lambda 0.75 | 0.235 | 0.357 | +0.069 | 0.513 | 0.343 | +0.003 | 1 | -0.014 | 0.366 |
| cosine + predicted opinion | penalty 2 | lambda 1.00 | 0.258 | 0.408 | +0.105 | 0.482 | 0.321 | +0.026 | 0.077 | +0.009 | 0.367 |
| cosine + predicted opinion | penalty K/k | lambda 0.50 | 0.213 | 0.184 | -0.027 | 0.534 | 0.391 | -0.020 | 0.222 | -0.036 | 0.00117 |
| cosine + predicted opinion | penalty K/k | lambda 0.75 | 0.207 | 0.153 | -0.011 | 0.520 | 0.378 | -0.026 | 0.0739 | -0.042 | 0.000506 |
| cosine + predicted opinion | penalty K/k | lambda 1.00 | 0.208 | 0.143 | +0.017 | 0.485 | 0.369 | -0.024 | 0.0221 | -0.041 | 0.00147 |
| predicted opinion | penalty 2 | lambda 0.50 | 0.234 | 0.286 | +0.039 | 0.529 | 0.385 | +0.001 | 1 | -0.015 | 0.136 |
| predicted opinion | penalty 2 | lambda 0.75 | 0.246 | 0.347 | +0.055 | 0.518 | 0.391 | +0.014 | 1 | -0.003 | 0.851 |
| predicted opinion | penalty 2 | lambda 1.00 | 0.268 | 0.449 | +0.089 | 0.496 | 0.392 | +0.035 | 0.0151 | +0.019 | 0.0878 |
| predicted opinion | penalty K/k | lambda 0.50 | 0.202 | 0.173 | -0.023 | 0.535 | 0.399 | -0.031 | 0.0137 | -0.047 | 5.46e-05 |
| predicted opinion | penalty K/k | lambda 0.75 | 0.202 | 0.163 | -0.021 | 0.531 | 0.396 | -0.030 | 0.0221 | -0.047 | 0.000161 |
| predicted opinion | penalty K/k | lambda 1.00 | 0.210 | 0.214 | +0.035 | 0.501 | 0.397 | -0.022 | 0.265 | -0.039 | 0.0143 |
| gold opinion (oracle) | penalty 2 | lambda 0.50 | 0.254 | 0.449 | +0.081 | 0.528 | 0.384 | +0.022 | 0.127 | +0.005 | 0.625 |
| gold opinion (oracle) | penalty 2 | lambda 0.75 | 0.269 | 0.510 | +0.106 | 0.522 | 0.385 | +0.037 | 0.000849 | +0.020 | 0.16 |
| gold opinion (oracle) | penalty 2 | lambda 1.00 | 0.269 | 0.500 | +0.102 | 0.521 | 0.385 | +0.037 | 0.000834 | +0.020 | 0.155 |
| gold opinion (oracle) | penalty K/k | lambda 0.50 | 0.164 | 0.173 | -0.005 | 0.534 | 0.395 | -0.069 | 7.65e-10 | -0.085 | 1.96e-08 |
| gold opinion (oracle) | penalty K/k | lambda 0.75 | 0.161 | 0.153 | +0.011 | 0.531 | 0.393 | -0.071 | 2.43e-09 | -0.087 | 1.48e-08 |
| gold opinion (oracle) | penalty K/k | lambda 1.00 | 0.160 | 0.153 | +0.011 | 0.530 | 0.395 | -0.073 | 1.54e-09 | -0.089 | 8.93e-09 |
| Top-K | 0.249 | 0.173 | -0.091 | 0.539 | 0.400 | +0.017 | 1 | +0.000 | 1 |
| MMR | 0.253 | 0.092 | -0.137 | 0.514 | 0.490 | +0.021 | 1 | +0.004 | 0.745 |
| Random | 0.232 | 0.222 | +0.001 | 0.479 | 0.409 | - | - | - | - |

## User defined query

Query: "I want to find reviews about breakfast quality and food variety."

Single case (Hilton Miami Downtown):

| Method | JS | Relevance | Diversity |
|---|---|---|---|
| Top-K | 0.1758 | 0.3427 | 0.4357 |
| MMR | 0.2889 | 0.3355 | 0.4648 |
| Proportional | 0.1946 | 0.3262 | 0.3841 |
| Proportional (penalty K/k) | 0.1758 | 0.3345 | 0.4101 |

Same query on all 50 hotels:

| Method | JS | Minority lost | Pos. bias | Relevance | Diversity | p vs Random (JS) |
|---|---|---|---|---|---|---|
| Top-K | 0.167 | 0.525 | +0.018 | 0.354 | 0.389 | 0.638 |
| MMR | 0.193 | 0.300 | -0.058 | 0.330 | 0.494 | 0.0208 |
| Proportional | 0.161 | 0.550 | +0.046 | 0.343 | 0.335 | 0.545 |
| Proportional (penalty K/k) | 0.169 | 0.500 | +0.026 | 0.348 | 0.381 | 0.989 |
| Random | 0.170 | 0.431 | +0.001 | 0.297 | 0.393 | - |
