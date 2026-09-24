# Sweep report: `llm_clinc150`

Base config: `configs/llm/clinc150_qwen3.yaml`. 4 variants.

## Spread across variants

- Accuracy: 0.750 to 0.818 (sd 0.026)
- ECE shipped: 0.161 to 0.236 (sd 0.029)
- ECE refit: 0.029 to 0.100 (sd 0.029)
- Refit temperature: 3.029 to 4.768 (sd 0.692)
- AUROC(correct), max_prob: 0.553 to 0.850 (sd 0.117)
- Under-confident as shipped (mean confidence < accuracy) in **0 of 4** variants.
- Coverage at 95% accuracy: point 0.000 to 0.536 (sd 0.219); risk-controlled 0.000 to 0.295 (sd 0.140).

## Per variant

| variant | accuracy | conf_minus_acc_shipped | ece_shipped | ece_refit | T_refit | auroc_maxprob | ood_auroc | cov95_point | acc95_point | cov95_rc | acc95_rc | tokens_per_option_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scores | 0.801 | 0.176 | 0.177 | 0.036 | 4.471 | 0.850 | 0.808 | 0.536 | 0.948 | 0.262 | 0.990 | n/a |
| verbalized | 0.750 | 0.236 | 0.236 | 0.100 | 3.029 | 0.553 | 0.529 | 0.000 | n/a | 0.000 | n/a | n/a |
| shuffle_1 | 0.818 | 0.160 | 0.161 | 0.032 | 4.587 | 0.821 | 0.844 | 0.491 | 0.959 | 0.000 | n/a | n/a |
| shuffle_2 | 0.807 | 0.172 | 0.173 | 0.029 | 4.768 | 0.788 | 0.810 | 0.487 | 0.934 | 0.295 | 0.968 | n/a |

## Per-class accuracy

| variant | banking | credit_cards | kitchen_and_dining | home | auto_and_commute | travel | utility | work | small_talk | meta |
|---|---|---|---|---|---|---|---|---|---|---|
| scores | 0.691 | 0.972 | 0.825 | 0.836 | 0.831 | 0.754 | 0.746 | 0.692 | 0.936 | 0.706 |
| verbalized | 0.802 | 0.930 | 0.590 | 0.700 | 0.746 | 0.825 | 0.610 | 0.585 | 0.925 | 0.746 |
| shuffle_1 | 0.735 | 0.965 | 0.952 | 0.771 | 0.866 | 0.696 | 0.814 | 0.931 | 0.676 | 0.802 |
| shuffle_2 | 0.852 | 0.923 | 0.765 | 0.893 | 0.796 | 0.702 | 0.737 | 0.836 | 0.954 | 0.556 |

## Figures

![fig_sweep_summary.png](figures/fig_sweep_summary.png)

![fig_sweep_per_class.png](figures/fig_sweep_per_class.png)
