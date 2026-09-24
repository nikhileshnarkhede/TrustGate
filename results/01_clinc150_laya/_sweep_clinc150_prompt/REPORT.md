# Sweep report: `clinc150_prompt`

Base config: `configs/clinc150_laya_en.yaml`. 8 variants.

## Spread across variants

- Accuracy: 0.239 to 0.585 (sd 0.109)
- ECE shipped: 0.091 to 0.236 (sd 0.042)
- ECE refit: 0.049 to 0.155 (sd 0.036)
- Refit temperature: 0.533 to 1.400 (sd 0.262)
- AUROC(correct), max_prob: 0.763 to 0.798 (sd 0.012)
- Under-confident as shipped (mean confidence < accuracy) in **5 of 8** variants.
- Coverage at 95% accuracy: point 0.009 to 0.152 (sd 0.046); risk-controlled 0.000 to 0.000 (sd 0.000).

## Per variant

| variant | accuracy | conf_minus_acc_shipped | ece_shipped | ece_refit | T_refit | auroc_maxprob | ood_auroc | cov95_point | acc95_point | cov95_rc | acc95_rc | tokens_per_option_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| descriptive | 0.585 | -0.201 | 0.201 | 0.049 | 0.559 | 0.795 | 0.747 | 0.092 | 0.956 | 0.000 | n/a | 17.000 |
| labels_only | 0.436 | 0.151 | 0.151 | 0.051 | 1.400 | 0.787 | 0.600 | 0.060 | 0.956 | 0.000 | n/a | n/a |
| alt_wording | 0.519 | -0.236 | 0.236 | 0.098 | 0.533 | 0.798 | 0.631 | 0.152 | 0.943 | 0.000 | n/a | 17.000 |
| intent_names | 0.292 | 0.084 | 0.151 | 0.155 | 0.965 | 0.785 | 0.518 | 0.024 | 0.880 | 0.000 | n/a | 17.000 |
| descriptive_long_head | 0.385 | -0.132 | 0.146 | 0.089 | 0.691 | 0.771 | 0.635 | 0.009 | 0.923 | 0.000 | n/a | n/a |
| intent_names_long_head | 0.239 | 0.014 | 0.125 | 0.135 | 0.754 | 0.796 | 0.481 | 0.047 | 0.920 | 0.000 | n/a | n/a |
| shuffle_1 | 0.481 | -0.088 | 0.091 | 0.062 | 0.715 | 0.790 | 0.692 | 0.108 | 0.953 | 0.000 | n/a | 17.000 |
| shuffle_2 | 0.483 | -0.159 | 0.159 | 0.080 | 0.688 | 0.763 | 0.645 | 0.022 | 0.969 | 0.000 | n/a | 17.000 |

## Per-class accuracy

| variant | banking | credit_cards | kitchen_and_dining | home | auto_and_commute | travel | utility | work | small_talk | meta |
|---|---|---|---|---|---|---|---|---|---|---|
| descriptive | 0.742 | 0.773 | 0.484 | 0.082 | 0.760 | 0.687 | 0.396 | 0.460 | 0.633 | 0.836 |
| labels_only | 0.736 | 0.647 | 0.569 | 0.096 | 0.633 | 0.598 | 0.198 | 0.222 | 0.064 | 0.593 |
| alt_wording | 0.653 | 0.482 | 0.309 | 0.704 | 0.727 | 0.547 | 0.258 | 0.542 | 0.167 | 0.804 |
| intent_names | 0.496 | 0.307 | 0.260 | 0.047 | 0.989 | 0.253 | 0.018 | 0.238 | 0.078 | 0.236 |
| descriptive_long_head | 0.460 | 0.231 | 0.087 | 0.002 | 0.787 | 0.418 | 0.367 | 0.200 | 0.418 | 0.880 |
| intent_names_long_head | 0.038 | 0.124 | 0.273 | 0.151 | 0.960 | 0.213 | 0.022 | 0.233 | 0.073 | 0.304 |
| shuffle_1 | 0.751 | 0.791 | 0.280 | 0.051 | 0.449 | 0.667 | 0.822 | 0.400 | 0.162 | 0.440 |
| shuffle_2 | 0.433 | 0.760 | 0.211 | 0.040 | 0.729 | 0.684 | 0.111 | 0.253 | 0.918 | 0.691 |

## Figures

![fig_sweep_summary.png](figures/fig_sweep_summary.png)

![fig_sweep_per_class.png](figures/fig_sweep_per_class.png)
