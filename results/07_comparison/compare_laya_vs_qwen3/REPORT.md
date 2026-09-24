# Comparison: `laya_vs_qwen3`

All methods evaluated on the item ids they share; temperatures refit on the same shared calibration items; 95% CIs from a paired bootstrap over the shared test items (accuracy and AUROC: percentile; ECE: basic bootstrap, because ECE is biased upward). `ECE-L2 deb.` = debiased L2 calibration error (Kumar et al., 2019), equal-mass bins. `rc` = risk-controlled threshold (target met with probability >= 1 - delta). Latency: `p50` = measured single-query median; `thr` = test-split seconds per item (sequential for LLM scores, batched for Laya), so `thr` rows are indicative only. All on one RTX 4060 Laptop GPU (8 GB); Banking77 K=77 LLM rows are inflated by VRAM spill to system memory.

## clinc150 (n_test = 1500, n_calib = 1000)

| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laya | 0.589 [0.563, 0.612] | 0.195 | -0.195 | 0.56 | 0.054 [0.025, 0.060] | 0.059 | 0.800 [0.777, 0.821] | 0.098 | 0.000 | 0.000 | 0.739 | 38 (p50) |
| Qwen scores | 0.801 [0.782, 0.821] | 0.177 | +0.176 | 4.47 | 0.036 [0.015, 0.043] | 0.031 | 0.850 [0.827, 0.871] | 0.536 | 0.262 | 0.616 | 0.808 | 365 (p50) |
| Qwen verbalized | 0.750 [0.728, 0.773] | 0.236 | +0.236 | 3.03 | 0.100 [0.077, 0.121] | 0.142 | 0.553 [0.529, 0.579] | 0.000 | 0.000 | 0.000 | 0.529 | 457 (thr) |
| Qwen SC n=3 | 0.798 [0.779, 0.818] | 0.059 | +0.059 | 1.10 | 0.013 [-0.008, 0.016] | 0.073 | 0.637 [0.605, 0.672] | 0.000 | 0.000 | 0.000 | 0.642 | 341 (thr) |
| Qwen SC n=10 | 0.802 [0.782, 0.821] | 0.134 | +0.134 | 1.38 | 0.037 [0.018, 0.049] | 0.084 | 0.639 [0.614, 0.666] | 0.000 | 0.000 | 0.000 | 0.608 | 341 (thr) |

Paired differences vs `Laya` (method minus reference):

| method | d accuracy | d ECE refit | d AUROC |
|---|---|---|---|
| Qwen scores | 0.212 [0.185, 0.241] | -0.018 [-0.037, 0.009] | 0.050 [0.020, 0.080] |
| Qwen verbalized | 0.161 [0.133, 0.190] | 0.046 [0.027, 0.084] | -0.247 [-0.279, -0.210] |
| Qwen SC n=3 | 0.209 [0.182, 0.239] | -0.040 [-0.061, -0.016] | -0.163 [-0.199, -0.123] |
| Qwen SC n=10 | 0.213 [0.186, 0.243] | -0.017 [-0.033, 0.014] | -0.161 [-0.193, -0.126] |

![reliability clinc150](figures/fig_reliability_clinc150.png)

## banking77_k10 (n_test = 400, n_calib = 647)

| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laya | 0.828 [0.787, 0.863] | 0.090 | +0.074 | 1.34 | 0.073 [0.035, 0.092] | 0.074 | 0.848 [0.809, 0.886] | 0.593 | 0.000 | 0.632 | 0.810 | 15 (thr) |
| Qwen scores | 0.890 [0.858, 0.920] | 0.092 | +0.088 | 3.22 | 0.033 [0.003, 0.039] | 0.040 | 0.931 [0.899, 0.959] | 0.868 | 0.730 | 0.897 | 0.858 | 150 (p50) |
| Qwen verbalized | 0.892 [0.860, 0.920] | 0.080 | +0.077 | 1.73 | 0.095 [0.068, 0.125] | 0.122 | 0.698 [0.627, 0.769] | 0.468 | 0.468 | 0.598 | 0.723 | 157 (thr) |
| Qwen SC n=3 | 0.890 [0.860, 0.917] | 0.066 | -0.036 | 0.95 | 0.044 [0.018, 0.071] | 0.067 | 0.696 [0.612, 0.773] | 0.000 | 0.000 | 0.000 | 0.582 | 164 (thr) |
| Qwen SC n=10 | 0.892 [0.860, 0.922] | 0.046 | +0.042 | 1.18 | 0.045 [0.017, 0.066] | 0.051 | 0.721 [0.637, 0.802] | 0.000 | 0.000 | 0.000 | 0.631 | 164 (thr) |

Paired differences vs `Laya` (method minus reference):

| method | d accuracy | d ECE refit | d AUROC |
|---|---|---|---|
| Qwen scores | 0.062 [0.022, 0.105] | -0.040 [-0.073, -0.009] | 0.083 [0.037, 0.128] |
| Qwen verbalized | 0.065 [0.025, 0.105] | 0.022 [-0.008, 0.077] | -0.149 [-0.228, -0.069] |
| Qwen SC n=3 | 0.062 [0.023, 0.103] | -0.029 [-0.062, 0.022] | -0.152 [-0.249, -0.068] |
| Qwen SC n=10 | 0.065 [0.027, 0.105] | -0.028 [-0.065, 0.021] | -0.127 [-0.219, -0.041] |

![reliability banking77_k10](figures/fig_reliability_banking77_k10.png)

## banking77_k77 (n_test = 1500, n_calib = 1000)

| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laya | 0.372 [0.347, 0.398] | 0.494 | +0.494 | 1.97 | 0.105 [0.079, 0.118] | 0.123 | 0.699 [0.670, 0.725] | 0.010 | 0.000 | 0.000 | n/a | 57 (p50) |
| Qwen scores | 0.537 [0.509, 0.563] | 0.405 | +0.405 | 4.74 | 0.045 [0.017, 0.053] | 0.047 | 0.796 [0.772, 0.816] | 0.093 | 0.000 | 0.000 | n/a | 4541 (thr) |
| Qwen verbalized | 0.340 [0.315, 0.364] | 0.631 | +0.621 | 3.33 | 0.045 [0.020, 0.059] | 0.121 | 0.575 [0.548, 0.601] | 0.000 | 0.000 | 0.000 | n/a | 5200 (thr) |
| Qwen SC n=3 | 0.539 [0.513, 0.566] | 0.121 | -0.111 | 0.91 | 0.040 [0.014, 0.063] | 0.044 | 0.557 [0.531, 0.584] | 0.000 | 0.000 | 0.000 | n/a | 4541 (thr) |
| Qwen SC n=10 | 0.533 [0.506, 0.561] | 0.153 | +0.153 | 1.17 | 0.088 [0.065, 0.114] | 0.103 | 0.620 [0.594, 0.645] | 0.000 | 0.000 | 0.000 | n/a | 4541 (thr) |

Paired differences vs `Laya` (method minus reference):

| method | d accuracy | d ECE refit | d AUROC |
|---|---|---|---|
| Qwen scores | 0.165 [0.130, 0.200] | -0.060 [-0.092, -0.038] | 0.097 [0.062, 0.131] |
| Qwen verbalized | -0.032 [-0.065, 0.001] | -0.060 [-0.086, -0.030] | -0.124 [-0.158, -0.086] |
| Qwen SC n=3 | 0.167 [0.133, 0.202] | -0.065 [-0.094, -0.027] | -0.142 [-0.178, -0.105] |
| Qwen SC n=10 | 0.161 [0.126, 0.197] | -0.017 [-0.043, 0.020] | -0.079 [-0.115, -0.045] |

![reliability banking77_k77](figures/fig_reliability_banking77_k77.png)

## massive_en (n_test = 1500, n_calib = 1000)

| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laya multilingual | 0.687 [0.663, 0.710] | 0.121 | +0.119 | 1.40 | 0.034 [0.008, 0.039] | 0.000 | 0.833 [0.811, 0.852] | 0.341 | 0.000 | 0.320 | n/a | 14 (p50) |
| Laya English | 0.663 [0.640, 0.684] | 0.101 | +0.081 | 0.72 | 0.092 [0.069, 0.105] | 0.109 | 0.837 [0.815, 0.859] | 0.279 | 0.000 | 0.222 | n/a | 29 (thr) |
| Qwen scores | 0.825 [0.805, 0.844] | 0.152 | +0.152 | 3.87 | 0.026 [0.002, 0.028] | 0.008 | 0.861 [0.841, 0.882] | 0.661 | 0.471 | 0.745 | n/a | 299 (p50) |
| Qwen verbalized | 0.767 [0.746, 0.790] | 0.207 | +0.207 | 2.38 | 0.093 [0.072, 0.112] | 0.109 | 0.668 [0.639, 0.697] | 0.000 | 0.000 | 0.000 | n/a | 247 (thr) |
| Qwen SC n=3 | 0.823 [0.804, 0.842] | 0.066 | -0.055 | 0.90 | 0.012 [-0.007, 0.018] | 0.033 | 0.568 [0.543, 0.595] | 0.000 | 0.000 | 0.000 | n/a | 299 (thr) |
| Qwen SC n=10 | 0.824 [0.805, 0.843] | 0.079 | +0.079 | 1.15 | 0.023 [0.003, 0.029] | 0.062 | 0.633 [0.605, 0.663] | 0.000 | 0.000 | 0.000 | n/a | 299 (thr) |

Paired differences vs `Laya multilingual` (method minus reference):

| method | d accuracy | d ECE refit | d AUROC |
|---|---|---|---|
| Laya English | -0.024 [-0.048, 0.003] | 0.058 [0.040, 0.085] | 0.005 [-0.022, 0.032] |
| Qwen scores | 0.138 [0.115, 0.162] | -0.008 [-0.028, 0.010] | 0.029 [0.001, 0.056] |
| Qwen verbalized | 0.081 [0.057, 0.105] | 0.059 [0.044, 0.093] | -0.165 [-0.199, -0.132] |
| Qwen SC n=3 | 0.137 [0.114, 0.161] | -0.022 [-0.036, 0.003] | -0.265 [-0.297, -0.231] |
| Qwen SC n=10 | 0.137 [0.113, 0.163] | -0.011 [-0.028, 0.014] | -0.200 [-0.232, -0.165] |

![reliability massive_en](figures/fig_reliability_massive_en.png)

## massive_de (n_test = 1500, n_calib = 1000)

| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laya multilingual | 0.588 [0.561, 0.613] | 0.175 | +0.175 | 1.70 | 0.023 [-0.011, 0.021] | 0.021 | 0.796 [0.774, 0.818] | 0.183 | 0.000 | 0.000 | n/a | 11 (thr) |
| Qwen scores | 0.774 [0.753, 0.794] | 0.196 | +0.196 | 3.90 | 0.037 [0.015, 0.046] | 0.043 | 0.821 [0.798, 0.844] | 0.480 | 0.000 | 0.557 | n/a | 301 (thr) |
| Qwen SC n=3 | 0.771 [0.749, 0.791] | 0.028 | -0.008 | 1.01 | 0.032 [0.013, 0.052] | 0.039 | 0.582 [0.555, 0.606] | 0.000 | 0.000 | 0.000 | n/a | 301 (thr) |

Paired differences vs `Laya multilingual` (method minus reference):

| method | d accuracy | d ECE refit | d AUROC |
|---|---|---|---|
| Qwen scores | 0.186 [0.157, 0.214] | 0.014 [0.004, 0.049] | 0.025 [-0.004, 0.053] |
| Qwen SC n=3 | 0.183 [0.153, 0.211] | 0.009 [0.001, 0.052] | -0.214 [-0.246, -0.183] |

![reliability massive_de](figures/fig_reliability_massive_de.png)

## massive_hi (n_test = 1500, n_calib = 1000)

| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laya multilingual | 0.473 [0.447, 0.497] | 0.251 | +0.251 | 1.87 | 0.031 [0.001, 0.035] | 0.027 | 0.778 [0.754, 0.802] | 0.105 | 0.000 | 0.000 | n/a | 12 (thr) |
| Qwen scores | 0.721 [0.698, 0.743] | 0.247 | +0.247 | 4.21 | 0.038 [0.013, 0.043] | 0.038 | 0.835 [0.813, 0.857] | 0.397 | 0.000 | 0.405 | n/a | 304 (thr) |
| Qwen SC n=3 | 0.715 [0.692, 0.739] | 0.049 | +0.049 | 1.05 | 0.019 [-0.005, 0.023] | 0.064 | 0.574 [0.551, 0.598] | 0.000 | 0.000 | 0.000 | n/a | 304 (thr) |

Paired differences vs `Laya multilingual` (method minus reference):

| method | d accuracy | d ECE refit | d AUROC |
|---|---|---|---|
| Qwen scores | 0.248 [0.219, 0.276] | 0.007 [-0.012, 0.031] | 0.056 [0.026, 0.088] |
| Qwen SC n=3 | 0.243 [0.214, 0.271] | -0.013 [-0.031, 0.014] | -0.205 [-0.235, -0.174] |

![reliability massive_hi](figures/fig_reliability_massive_hi.png)

## massive_km (n_test = 1500, n_calib = 1000)

| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laya multilingual | 0.173 [0.155, 0.192] | 0.516 | +0.516 | 3.99 | 0.012 [-0.010, 0.016] | 0.000 | 0.605 [0.567, 0.641] | 0.000 | 0.000 | 0.000 | n/a | 15 (thr) |
| Qwen scores | 0.511 [0.485, 0.535] | 0.435 | +0.434 | 4.81 | 0.080 [0.054, 0.091] | 0.093 | 0.765 [0.742, 0.789] | 0.145 | 0.000 | 0.117 | n/a | 307 (thr) |
| Qwen verbalized | 0.449 [0.424, 0.473] | 0.530 | +0.530 | 4.23 | 0.013 [-0.011, 0.023] | 0.030 | 0.579 [0.561, 0.595] | 0.000 | 0.000 | 0.000 | n/a | 490 (thr) |
| Qwen SC n=3 | 0.502 [0.477, 0.527] | 0.249 | +0.249 | 1.41 | 0.010 [-0.014, 0.016] | 0.013 | 0.545 [0.530, 0.561] | 0.000 | 0.000 | 0.000 | n/a | 307 (thr) |

Paired differences vs `Laya multilingual` (method minus reference):

| method | d accuracy | d ECE refit | d AUROC |
|---|---|---|---|
| Qwen scores | 0.338 [0.306, 0.369] | 0.068 [0.045, 0.092] | 0.160 [0.116, 0.205] |
| Qwen verbalized | 0.276 [0.247, 0.307] | 0.002 [-0.018, 0.026] | -0.026 [-0.064, 0.017] |
| Qwen SC n=3 | 0.329 [0.297, 0.361] | -0.002 [-0.022, 0.019] | -0.059 [-0.096, -0.017] |

![reliability massive_km](figures/fig_reliability_massive_km.png)

## Overview

![fig_compare_bars.png](figures/fig_compare_bars.png)