# Option-position bias: `clinc150_order`

11 option orders of the same question, 4500 test items each.

## Headline

- Accuracy across orders: mean 0.524, range 0.481 to 0.591, SD 0.039.
- Items predicted identically under every order: **0.282**; mean pairwise agreement between two orders: 0.619.
- Predicted share by position vs gold share: chi-square 7802.7, p = 0.00e+00.
- Position vs class-centred recall: Spearman rho = 0.402, p = 1.37e-05 (negative = options shown later are recalled less).
- Median ratio of order-induced recall SD to binomial sampling SD: **5.3x** (1x = order makes no difference beyond sampling noise).

## Share of predictions by displayed position

| position | predicted share (mean) | min | max | gold share | bias |
|---|---|---|---|---|---|
| 1 | 0.067 | 0.023 | 0.165 | 0.100 | -0.033 |
| 2 | 0.057 | 0.012 | 0.120 | 0.100 | -0.043 |
| 3 | 0.050 | 0.002 | 0.094 | 0.100 | -0.050 |
| 4 | 0.076 | 0.005 | 0.191 | 0.100 | -0.024 |
| 5 | 0.129 | 0.004 | 0.318 | 0.100 | +0.029 |
| 6 | 0.083 | 0.008 | 0.146 | 0.100 | -0.017 |
| 7 | 0.112 | 0.004 | 0.336 | 0.100 | +0.012 |
| 8 | 0.111 | 0.053 | 0.342 | 0.100 | +0.011 |
| 9 | 0.129 | 0.004 | 0.451 | 0.100 | +0.029 |
| 10 | 0.187 | 0.006 | 0.418 | 0.100 | +0.087 |

## Per-class recall across orders

| class | mean | min | max | SD over orders | binomial SD | ratio |
|---|---|---|---|---|---|---|
| banking | 0.677 | 0.433 | 0.878 | 0.150 | 0.022 | 6.8 |
| credit_cards | 0.793 | 0.744 | 0.898 | 0.052 | 0.019 | 2.7 |
| kitchen_and_dining | 0.369 | 0.211 | 0.656 | 0.137 | 0.023 | 6.0 |
| home | 0.049 | 0.020 | 0.082 | 0.019 | 0.010 | 1.8 |
| auto_and_commute | 0.660 | 0.449 | 0.798 | 0.104 | 0.022 | 4.7 |
| travel | 0.682 | 0.651 | 0.707 | 0.018 | 0.022 | 0.8 |
| utility | 0.384 | 0.078 | 0.822 | 0.251 | 0.023 | 11.0 |
| work | 0.425 | 0.253 | 0.513 | 0.074 | 0.023 | 3.2 |
| small_talk | 0.619 | 0.162 | 0.938 | 0.267 | 0.023 | 11.7 |
| meta | 0.588 | 0.193 | 0.951 | 0.213 | 0.023 | 9.2 |

## Accuracy per order

| order | accuracy |
|---|---|
| descriptive | 0.585 |
| shuffle_1 | 0.481 |
| shuffle_2 | 0.483 |
| shuffle_3 | 0.506 |
| shuffle_4 | 0.526 |
| shuffle_5 | 0.505 |
| shuffle_6 | 0.511 |
| shuffle_7 | 0.591 |
| shuffle_8 | 0.556 |
| shuffle_9 | 0.536 |
| shuffle_10 | 0.489 |

## Figures

![fig_position_share.png](figures/fig_position_share.png)

![fig_position_recall.png](figures/fig_position_recall.png)

![fig_position_heatmap.png](figures/fig_position_heatmap.png)
