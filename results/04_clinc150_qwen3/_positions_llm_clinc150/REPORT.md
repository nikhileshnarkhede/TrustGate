# Option-position bias: `llm_clinc150`

3 option orders of the same question, 1500 test items each.

## Headline

- Accuracy across orders: mean 0.808, range 0.801 to 0.818, SD 0.009.
- Items predicted identically under every order: **0.783**; mean pairwise agreement between two orders: 0.849.
- Predicted share by position vs gold share: chi-square 114.3, p = 1.99e-20.
- Position vs class-centred recall: Spearman rho = 0.164, p = 3.86e-01 (negative = options shown later are recalled less).
- Median ratio of order-induced recall SD to binomial sampling SD: **2.2x** (1x = order makes no difference beyond sampling noise).

## Share of predictions by displayed position

| position | predicted share (mean) | min | max | gold share | bias |
|---|---|---|---|---|---|
| 1 | 0.094 | 0.087 | 0.102 | 0.111 | -0.017 |
| 2 | 0.102 | 0.097 | 0.109 | 0.099 | +0.003 |
| 3 | 0.099 | 0.092 | 0.104 | 0.108 | -0.008 |
| 4 | 0.097 | 0.091 | 0.101 | 0.093 | +0.004 |
| 5 | 0.079 | 0.050 | 0.099 | 0.091 | -0.013 |
| 6 | 0.114 | 0.109 | 0.122 | 0.113 | +0.001 |
| 7 | 0.098 | 0.095 | 0.102 | 0.095 | +0.002 |
| 8 | 0.089 | 0.076 | 0.109 | 0.095 | -0.006 |
| 9 | 0.147 | 0.101 | 0.175 | 0.103 | +0.044 |
| 10 | 0.080 | 0.073 | 0.091 | 0.091 | -0.010 |

## Per-class recall across orders

| class | mean | min | max | SD over orders | binomial SD | ratio |
|---|---|---|---|---|---|---|
| banking | 0.759 | 0.691 | 0.852 | 0.083 | 0.034 | 2.5 |
| credit_cards | 0.953 | 0.923 | 0.972 | 0.026 | 0.018 | 1.5 |
| kitchen_and_dining | 0.847 | 0.765 | 0.952 | 0.095 | 0.028 | 3.4 |
| home | 0.833 | 0.771 | 0.893 | 0.061 | 0.031 | 1.9 |
| auto_and_commute | 0.831 | 0.796 | 0.866 | 0.035 | 0.031 | 1.1 |
| travel | 0.717 | 0.696 | 0.754 | 0.032 | 0.034 | 0.9 |
| utility | 0.766 | 0.737 | 0.814 | 0.042 | 0.039 | 1.1 |
| work | 0.820 | 0.692 | 0.931 | 0.120 | 0.030 | 3.9 |
| small_talk | 0.855 | 0.676 | 0.954 | 0.155 | 0.027 | 5.8 |
| meta | 0.688 | 0.556 | 0.802 | 0.124 | 0.041 | 3.0 |

## Accuracy per order

| order | accuracy |
|---|---|
| scores | 0.801 |
| shuffle_1 | 0.818 |
| shuffle_2 | 0.807 |

## Figures

![fig_position_share.png](figures/fig_position_share.png)

![fig_position_recall.png](figures/fig_position_recall.png)

![fig_position_heatmap.png](figures/fig_position_heatmap.png)
