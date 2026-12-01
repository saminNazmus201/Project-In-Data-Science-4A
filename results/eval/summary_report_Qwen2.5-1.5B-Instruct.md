# Summary level evaluation (Qwen/Qwen2.5-1.5B-Instruct)

100 hotel-aspect cases x 5 methods. NLI: cross-encoder/nli-deberta-v3-small. Sentiment: cardiffnlp/twitter-roberta-base-sentiment-latest. NLI support score is the mean over the summary sentences of the highest entailment probability against any evidence sentence. Mean with 95% bootstrap CI over the cases.

| Method | Has citation | Invalid citation | NLI support score | Supported sentences | Contradicted | Citation precision | Polarity gap to pool | Polarity gap to evidence | Mentions a complaint | Minority lost | ROUGE-L | Words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Top-K | 0.380 [0.290, 0.480] | 0.000 [0.000, 0.000] | 0.110 [0.084, 0.137] | 0.111 [0.081, 0.141] | 0.412 [0.375, 0.450] | 0.125 [0.037, 0.230] | 0.342 [0.294, 0.393] | 0.293 [0.254, 0.332] | 0.870 [0.800, 0.930] | 0.122 [0.061, 0.194] | 0.105 [0.100, 0.110] | 86 |
| MMR | 0.420 [0.320, 0.520] | 0.000 [0.000, 0.000] | 0.101 [0.076, 0.128] | 0.099 [0.072, 0.128] | 0.381 [0.339, 0.423] | 0.177 [0.071, 0.296] | 0.396 [0.348, 0.445] | 0.286 [0.247, 0.326] | 0.930 [0.880, 0.980] | 0.061 [0.020, 0.112] | 0.108 [0.103, 0.113] | 82 |
| Proportional | 0.410 [0.310, 0.510] | 0.000 [0.000, 0.000] | 0.106 [0.078, 0.137] | 0.101 [0.070, 0.135] | 0.440 [0.397, 0.483] | 0.146 [0.049, 0.268] | 0.278 [0.242, 0.317] | 0.300 [0.260, 0.341] | 0.880 [0.810, 0.940] | 0.112 [0.051, 0.184] | 0.106 [0.102, 0.111] | 83 |
| Proportional K/k | 0.460 [0.360, 0.560] | 0.000 [0.000, 0.000] | 0.081 [0.059, 0.104] | 0.069 [0.046, 0.093] | 0.482 [0.438, 0.526] | 0.109 [0.022, 0.196] | 0.252 [0.217, 0.288] | 0.263 [0.224, 0.303] | 0.820 [0.740, 0.890] | 0.163 [0.092, 0.235] | 0.105 [0.100, 0.110] | 83 |
| Random | 0.350 [0.260, 0.440] | 0.000 [0.000, 0.000] | 0.088 [0.063, 0.114] | 0.085 [0.058, 0.114] | 0.427 [0.388, 0.467] | 0.143 [0.029, 0.257] | 0.286 [0.246, 0.329] | 0.306 [0.271, 0.341] | 0.810 [0.730, 0.880] | 0.184 [0.112, 0.265] | 0.106 [0.101, 0.111] | 85 |

## Paired differences, a minus b (Holm over the tests of each metric)

| Metric | a vs b | Mean diff [95% CI] | Holm p |
|---|---|---|---|
| Has citation | Proportional K/k vs Top-K | +0.080 [-0.060, +0.220] | 1 |
| Has citation | Proportional K/k vs MMR | +0.040 [-0.080, +0.160] | 1 |
| Has citation | Proportional K/k vs Random | +0.110 [-0.010, +0.230] | 0.547 |
| Has citation | Proportional vs Top-K | +0.030 [-0.080, +0.150] | 1 |
| Has citation | Proportional vs MMR | -0.010 [-0.140, +0.120] | 1 |
| Has citation | Proportional vs Random | +0.060 [-0.040, +0.160] | 1 |
| Has citation | Proportional K/k vs Proportional | +0.050 [-0.070, +0.170] | 1 |
| Invalid citation | Proportional K/k vs Top-K | +0.000 [+0.000, +0.000] | 1 |
| Invalid citation | Proportional K/k vs MMR | +0.000 [+0.000, +0.000] | 1 |
| Invalid citation | Proportional K/k vs Random | +0.000 [+0.000, +0.000] | 1 |
| Invalid citation | Proportional vs Top-K | +0.000 [+0.000, +0.000] | 1 |
| Invalid citation | Proportional vs MMR | +0.000 [+0.000, +0.000] | 1 |
| Invalid citation | Proportional vs Random | +0.000 [+0.000, +0.000] | 1 |
| Invalid citation | Proportional K/k vs Proportional | +0.000 [+0.000, +0.000] | 1 |
| NLI support score | Proportional K/k vs Top-K | -0.030 [-0.063, +0.006] | 0.54 |
| NLI support score | Proportional K/k vs MMR | -0.021 [-0.057, +0.016] | 1 |
| NLI support score | Proportional K/k vs Random | -0.007 [-0.044, +0.029] | 1 |
| NLI support score | Proportional vs Top-K | -0.004 [-0.041, +0.034] | 1 |
| NLI support score | Proportional vs MMR | +0.005 [-0.034, +0.043] | 1 |
| NLI support score | Proportional vs Random | +0.018 [-0.021, +0.058] | 1 |
| NLI support score | Proportional K/k vs Proportional | -0.025 [-0.062, +0.010] | 1 |
| Supported sentences | Proportional K/k vs Top-K | -0.042 [-0.079, -0.003] | 0.254 |
| Supported sentences | Proportional K/k vs MMR | -0.031 [-0.070, +0.008] | 0.42 |
| Supported sentences | Proportional K/k vs Random | -0.017 [-0.056, +0.021] | 1 |
| Supported sentences | Proportional vs Top-K | -0.010 [-0.053, +0.034] | 1 |
| Supported sentences | Proportional vs MMR | +0.001 [-0.042, +0.043] | 1 |
| Supported sentences | Proportional vs Random | +0.015 [-0.028, +0.060] | 1 |
| Supported sentences | Proportional K/k vs Proportional | -0.032 [-0.072, +0.006] | 0.916 |
| Contradicted | Proportional K/k vs Top-K | +0.070 [+0.020, +0.121] | 0.0628 |
| Contradicted | Proportional K/k vs MMR | +0.101 [+0.046, +0.157] | 0.0129 |
| Contradicted | Proportional K/k vs Random | +0.055 [-0.006, +0.115] | 0.276 |
| Contradicted | Proportional vs Top-K | +0.028 [-0.027, +0.083] | 0.887 |
| Contradicted | Proportional vs MMR | +0.059 [+0.002, +0.116] | 0.276 |
| Contradicted | Proportional vs Random | +0.012 [-0.048, +0.075] | 0.887 |
| Contradicted | Proportional K/k vs Proportional | +0.042 [-0.015, +0.100] | 0.726 |
| Citation precision | Proportional K/k vs Top-K | -0.021 [-0.188, +0.167] | 1 |
| Citation precision | Proportional K/k vs MMR | -0.168 [-0.360, +0.000] | 0.602 |
| Citation precision | Proportional K/k vs Random | +0.048 [-0.143, +0.238] | 1 |
| Citation precision | Proportional vs Top-K | +0.021 [-0.121, +0.167] | 1 |
| Citation precision | Proportional vs MMR | -0.150 [-0.400, +0.100] | 1 |
| Citation precision | Proportional vs Random | +0.083 [-0.083, +0.250] | 1 |
| Citation precision | Proportional K/k vs Proportional | +0.000 [-0.174, +0.174] | 1 |
| Polarity gap to pool | Proportional K/k vs Top-K | -0.091 [-0.143, -0.039] | 0.0162 |
| Polarity gap to pool | Proportional K/k vs MMR | -0.145 [-0.198, -0.089] | 7.19e-05 |
| Polarity gap to pool | Proportional K/k vs Random | -0.034 [-0.083, +0.014] | 0.553 |
| Polarity gap to pool | Proportional vs Top-K | -0.064 [-0.119, -0.010] | 0.553 |
| Polarity gap to pool | Proportional vs MMR | -0.118 [-0.178, -0.057] | 0.00242 |
| Polarity gap to pool | Proportional vs Random | -0.007 [-0.055, +0.039] | 0.786 |
| Polarity gap to pool | Proportional K/k vs Proportional | -0.027 [-0.065, +0.010] | 0.553 |
| Polarity gap to evidence | Proportional K/k vs Top-K | -0.029 [-0.077, +0.019] | 0.814 |
| Polarity gap to evidence | Proportional K/k vs MMR | -0.023 [-0.071, +0.025] | 1 |
| Polarity gap to evidence | Proportional K/k vs Random | -0.042 [-0.090, +0.005] | 0.673 |
| Polarity gap to evidence | Proportional vs Top-K | +0.008 [-0.038, +0.052] | 1 |
| Polarity gap to evidence | Proportional vs MMR | +0.014 [-0.035, +0.065] | 1 |
| Polarity gap to evidence | Proportional vs Random | -0.005 [-0.053, +0.043] | 1 |
| Polarity gap to evidence | Proportional K/k vs Proportional | -0.037 [-0.081, +0.006] | 0.673 |
| Mentions a complaint | Proportional K/k vs Top-K | -0.050 [-0.120, +0.020] | 0.76 |
| Mentions a complaint | Proportional K/k vs MMR | -0.110 [-0.190, -0.030] | 0.0534 |
| Mentions a complaint | Proportional K/k vs Random | +0.010 [-0.080, +0.100] | 1 |
| Mentions a complaint | Proportional vs Top-K | +0.010 [-0.060, +0.080] | 1 |
| Mentions a complaint | Proportional vs MMR | -0.050 [-0.120, +0.010] | 0.76 |
| Mentions a complaint | Proportional vs Random | +0.070 [-0.020, +0.160] | 0.76 |
| Mentions a complaint | Proportional K/k vs Proportional | -0.060 [-0.140, +0.020] | 0.76 |
| Minority lost | Proportional K/k vs Top-K | +0.041 [-0.031, +0.112] | 0.901 |
| Minority lost | Proportional K/k vs MMR | +0.102 [+0.031, +0.184] | 0.0869 |
| Minority lost | Proportional K/k vs Random | -0.020 [-0.112, +0.071] | 1 |
| Minority lost | Proportional vs Top-K | -0.010 [-0.092, +0.061] | 1 |
| Minority lost | Proportional vs MMR | +0.051 [-0.010, +0.122] | 0.76 |
| Minority lost | Proportional vs Random | -0.071 [-0.163, +0.020] | 0.76 |
| Minority lost | Proportional K/k vs Proportional | +0.051 [-0.031, +0.133] | 0.901 |
| ROUGE-L | Proportional K/k vs Top-K | -0.000 [-0.004, +0.004] | 1 |
| ROUGE-L | Proportional K/k vs MMR | -0.003 [-0.008, +0.002] | 1 |
| ROUGE-L | Proportional K/k vs Random | -0.001 [-0.006, +0.004] | 1 |
| ROUGE-L | Proportional vs Top-K | +0.001 [-0.003, +0.006] | 1 |
| ROUGE-L | Proportional vs MMR | -0.002 [-0.007, +0.003] | 1 |
| ROUGE-L | Proportional vs Random | +0.000 [-0.005, +0.006] | 1 |
| ROUGE-L | Proportional K/k vs Proportional | -0.001 [-0.006, +0.003] | 1 |
| Words | Proportional K/k vs Top-K | -2.450 [-7.160, +2.370] | 1 |
| Words | Proportional K/k vs MMR | +0.760 [-4.160, +5.740] | 1 |
| Words | Proportional K/k vs Random | -1.960 [-7.660, +3.780] | 1 |
| Words | Proportional vs Top-K | -2.670 [-7.670, +2.440] | 1 |
| Words | Proportional vs MMR | +0.540 [-4.750, +5.840] | 1 |
| Words | Proportional vs Random | -2.180 [-7.680, +3.220] | 1 |
| Words | Proportional K/k vs Proportional | +0.220 [-4.270, +4.790] | 1 |
