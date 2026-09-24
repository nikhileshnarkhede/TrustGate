# Cascade: `laya_vs_qwen3`

Thresholds set on shared calibration items, evaluated on shared test items. `human` = routed to a person. `risk_controlled` guarantees the target with probability >= 1 - delta (split across the two cascade tiers). Latency = GPU ms per ticket (cascade pays tier 1 on every ticket and tier 2 on everything tier 1 defers), from each tier's measured p50 where available, else test-split seconds per item; see the compare report for which. Banking77 K=77 LLM latency is inflated by VRAM spill on the 8 GB test GPU.

## clinc150

| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | latency ms | OOS auto-routed |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | point | Laya only | 0.269 | 0.889 | 0.269 | 0.000 | 0.731 | 38 | 0.062 |
| 0.90 | point | Qwen scores only | 0.799 | 0.897 | 0.799 | 0.000 | 0.201 | 365 | 0.324 |
| 0.90 | point | cascade | 0.755 | 0.897 | 0.269 | 0.485 | 0.245 | 304 | 0.266 |
| 0.90 | risk_controlled | Laya only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 38 | 0.000 |
| 0.90 | risk_controlled | Qwen scores only | 0.616 | 0.936 | 0.616 | 0.000 | 0.384 | 365 | 0.154 |
| 0.90 | risk_controlled | cascade | 0.616 | 0.936 | 0.000 | 0.616 | 0.384 | 403 | 0.154 |
| 0.95 | point | Laya only | 0.098 | 0.966 | 0.098 | 0.000 | 0.902 | 38 | 0.018 |
| 0.95 | point | Qwen scores only | 0.536 | 0.948 | 0.536 | 0.000 | 0.464 | 365 | 0.094 |
| 0.95 | point | cascade | 0.552 | 0.953 | 0.098 | 0.454 | 0.448 | 367 | 0.100 |
| 0.95 | risk_controlled | Laya only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 38 | 0.000 |
| 0.95 | risk_controlled | Qwen scores only | 0.262 | 0.990 | 0.262 | 0.000 | 0.738 | 365 | 0.024 |
| 0.95 | risk_controlled | cascade | 0.246 | 0.992 | 0.000 | 0.246 | 0.754 | 403 | 0.022 |

![cascade clinc150](figures/fig_cascade_clinc150.png)

## banking77_k10

| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | latency ms | OOS auto-routed |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | point | Laya only | 0.850 | 0.876 | 0.850 | 0.000 | 0.150 | 15 | 0.436 |
| 0.90 | point | Qwen scores only | 0.955 | 0.919 | 0.955 | 0.000 | 0.045 | 150 | 0.620 |
| 0.90 | point | cascade | 0.900 | 0.883 | 0.850 | 0.050 | 0.100 | 38 | 0.474 |
| 0.90 | risk_controlled | Laya only | 0.632 | 0.957 | 0.632 | 0.000 | 0.368 | 15 | 0.200 |
| 0.90 | risk_controlled | Qwen scores only | 0.897 | 0.947 | 0.897 | 0.000 | 0.103 | 150 | 0.434 |
| 0.90 | risk_controlled | cascade | 0.590 | 0.970 | 0.590 | 0.000 | 0.410 | 77 | 0.158 |
| 0.95 | point | Laya only | 0.593 | 0.970 | 0.593 | 0.000 | 0.407 | 15 | 0.158 |
| 0.95 | point | Qwen scores only | 0.868 | 0.960 | 0.868 | 0.000 | 0.132 | 150 | 0.376 |
| 0.95 | point | cascade | 0.777 | 0.971 | 0.593 | 0.185 | 0.223 | 76 | 0.252 |
| 0.95 | risk_controlled | Laya only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 15 | 0.000 |
| 0.95 | risk_controlled | Qwen scores only | 0.730 | 0.990 | 0.730 | 0.000 | 0.270 | 150 | 0.158 |
| 0.95 | risk_controlled | cascade | 0.720 | 0.990 | 0.000 | 0.720 | 0.280 | 165 | 0.134 |

![cascade banking77_k10](figures/fig_cascade_banking77_k10.png)

## banking77_k77

| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | latency ms | OOS auto-routed |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | point | Laya only | 0.013 | 0.895 | 0.013 | 0.000 | 0.987 | 57 | n/a |
| 0.90 | point | Qwen scores only | 0.125 | 0.915 | 0.125 | 0.000 | 0.875 | 4541 | n/a |
| 0.90 | point | cascade | 0.135 | 0.911 | 0.013 | 0.122 | 0.865 | 4541 | n/a |
| 0.90 | risk_controlled | Laya only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 57 | n/a |
| 0.90 | risk_controlled | Qwen scores only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 4541 | n/a |
| 0.90 | risk_controlled | cascade | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 4598 | n/a |
| 0.95 | point | Laya only | 0.010 | 0.933 | 0.010 | 0.000 | 0.990 | 57 | n/a |
| 0.95 | point | Qwen scores only | 0.093 | 0.935 | 0.093 | 0.000 | 0.907 | 4541 | n/a |
| 0.95 | point | cascade | 0.101 | 0.934 | 0.010 | 0.091 | 0.899 | 4553 | n/a |
| 0.95 | risk_controlled | Laya only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 57 | n/a |
| 0.95 | risk_controlled | Qwen scores only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 4541 | n/a |
| 0.95 | risk_controlled | cascade | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 4598 | n/a |

![cascade banking77_k77](figures/fig_cascade_banking77_k77.png)

## massive_en

| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | latency ms | OOS auto-routed |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | point | Laya multilingual only | 0.469 | 0.922 | 0.469 | 0.000 | 0.531 | 14 | n/a |
| 0.90 | point | Qwen scores only | 0.868 | 0.888 | 0.868 | 0.000 | 0.132 | 299 | n/a |
| 0.90 | point | cascade | 0.785 | 0.912 | 0.469 | 0.316 | 0.215 | 173 | n/a |
| 0.90 | risk_controlled | Laya multilingual only | 0.320 | 0.952 | 0.320 | 0.000 | 0.680 | 14 | n/a |
| 0.90 | risk_controlled | Qwen scores only | 0.745 | 0.925 | 0.745 | 0.000 | 0.255 | 299 | n/a |
| 0.90 | risk_controlled | cascade | 0.597 | 0.953 | 0.320 | 0.277 | 0.403 | 218 | n/a |
| 0.95 | point | Laya multilingual only | 0.341 | 0.941 | 0.341 | 0.000 | 0.659 | 14 | n/a |
| 0.95 | point | Qwen scores only | 0.661 | 0.945 | 0.661 | 0.000 | 0.339 | 299 | n/a |
| 0.95 | point | cascade | 0.606 | 0.947 | 0.341 | 0.265 | 0.394 | 211 | n/a |
| 0.95 | risk_controlled | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 14 | n/a |
| 0.95 | risk_controlled | Qwen scores only | 0.471 | 0.975 | 0.471 | 0.000 | 0.529 | 299 | n/a |
| 0.95 | risk_controlled | cascade | 0.305 | 0.993 | 0.000 | 0.305 | 0.695 | 314 | n/a |

![cascade massive_en](figures/fig_cascade_massive_en.png)

## massive_de

| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | latency ms | OOS auto-routed |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | point | Laya multilingual only | 0.311 | 0.897 | 0.311 | 0.000 | 0.689 | 11 | n/a |
| 0.90 | point | Qwen scores only | 0.683 | 0.898 | 0.683 | 0.000 | 0.317 | 301 | n/a |
| 0.90 | point | cascade | 0.684 | 0.891 | 0.311 | 0.373 | 0.316 | 219 | n/a |
| 0.90 | risk_controlled | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 11 | n/a |
| 0.90 | risk_controlled | Qwen scores only | 0.557 | 0.937 | 0.557 | 0.000 | 0.443 | 301 | n/a |
| 0.90 | risk_controlled | cascade | 0.506 | 0.950 | 0.000 | 0.506 | 0.494 | 312 | n/a |
| 0.95 | point | Laya multilingual only | 0.183 | 0.938 | 0.183 | 0.000 | 0.817 | 11 | n/a |
| 0.95 | point | Qwen scores only | 0.480 | 0.951 | 0.480 | 0.000 | 0.520 | 301 | n/a |
| 0.95 | point | cascade | 0.503 | 0.940 | 0.183 | 0.320 | 0.497 | 257 | n/a |
| 0.95 | risk_controlled | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 11 | n/a |
| 0.95 | risk_controlled | Qwen scores only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 301 | n/a |
| 0.95 | risk_controlled | cascade | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 312 | n/a |

![cascade massive_de](figures/fig_cascade_massive_de.png)

## massive_hi

| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | latency ms | OOS auto-routed |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | point | Laya multilingual only | 0.145 | 0.940 | 0.145 | 0.000 | 0.855 | 12 | n/a |
| 0.90 | point | Qwen scores only | 0.543 | 0.914 | 0.543 | 0.000 | 0.457 | 304 | n/a |
| 0.90 | point | cascade | 0.542 | 0.916 | 0.145 | 0.397 | 0.458 | 272 | n/a |
| 0.90 | risk_controlled | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 12 | n/a |
| 0.90 | risk_controlled | Qwen scores only | 0.405 | 0.942 | 0.405 | 0.000 | 0.595 | 304 | n/a |
| 0.90 | risk_controlled | cascade | 0.382 | 0.948 | 0.000 | 0.382 | 0.618 | 316 | n/a |
| 0.95 | point | Laya multilingual only | 0.105 | 0.956 | 0.105 | 0.000 | 0.895 | 12 | n/a |
| 0.95 | point | Qwen scores only | 0.397 | 0.945 | 0.397 | 0.000 | 0.603 | 304 | n/a |
| 0.95 | point | cascade | 0.421 | 0.945 | 0.105 | 0.315 | 0.579 | 284 | n/a |
| 0.95 | risk_controlled | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 12 | n/a |
| 0.95 | risk_controlled | Qwen scores only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 304 | n/a |
| 0.95 | risk_controlled | cascade | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 316 | n/a |

![cascade massive_hi](figures/fig_cascade_massive_hi.png)

## massive_km

| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | latency ms | OOS auto-routed |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | point | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 15 | n/a |
| 0.90 | point | Qwen scores only | 0.252 | 0.902 | 0.252 | 0.000 | 0.748 | 307 | n/a |
| 0.90 | point | cascade | 0.252 | 0.902 | 0.000 | 0.252 | 0.748 | 322 | n/a |
| 0.90 | risk_controlled | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 15 | n/a |
| 0.90 | risk_controlled | Qwen scores only | 0.117 | 0.966 | 0.117 | 0.000 | 0.883 | 307 | n/a |
| 0.90 | risk_controlled | cascade | 0.117 | 0.966 | 0.000 | 0.117 | 0.883 | 322 | n/a |
| 0.95 | point | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 15 | n/a |
| 0.95 | point | Qwen scores only | 0.145 | 0.949 | 0.145 | 0.000 | 0.855 | 307 | n/a |
| 0.95 | point | cascade | 0.145 | 0.949 | 0.000 | 0.145 | 0.855 | 322 | n/a |
| 0.95 | risk_controlled | Laya multilingual only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 15 | n/a |
| 0.95 | risk_controlled | Qwen scores only | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 307 | n/a |
| 0.95 | risk_controlled | cascade | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 322 | n/a |

![cascade massive_km](figures/fig_cascade_massive_km.png)
