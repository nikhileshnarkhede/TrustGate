# Sweep report: `llm_banking77`

Base config: `configs/llm/banking77_qwen3.yaml`. 4 variants.

## Spread across variants

- Accuracy: 0.340 to 0.892 (sd 0.237)
- ECE shipped: 0.080 to 0.631 (sd 0.230)
- ECE refit: 0.033 to 0.095 (sd 0.024)
- Refit temperature: 1.726 to 4.743 (sd 1.068)
- AUROC(correct), max_prob: 0.575 to 0.931 (sd 0.130)
- Under-confident as shipped (mean confidence < accuracy) in **0 of 4** variants.
- Coverage at 95% accuracy: point 0.000 to 0.868 (sd 0.343); risk-controlled 0.000 to 0.730 (sd 0.313).

## Per variant

| variant | accuracy | conf_minus_acc_shipped | ece_shipped | ece_refit | T_refit | auroc_maxprob | ood_auroc | cov95_point | acc95_point | cov95_rc | acc95_rc | tokens_per_option_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k10_scores | 0.890 | 0.088 | 0.092 | 0.033 | 3.222 | 0.931 | 0.858 | 0.868 | 0.960 | 0.730 | 0.990 | n/a |
| k10_verbalized | 0.892 | 0.077 | 0.080 | 0.095 | 1.726 | 0.698 | 0.723 | 0.468 | 0.963 | 0.468 | 0.963 | n/a |
| k77_scores | 0.537 | 0.405 | 0.405 | 0.045 | 4.743 | 0.796 | n/a | 0.093 | 0.935 | 0.000 | n/a | n/a |
| k77_verbalized | 0.340 | 0.621 | 0.631 | 0.045 | 3.327 | 0.575 | n/a | 0.000 | n/a | 0.000 | n/a | n/a |

## Figures

![fig_sweep_summary.png](figures/fig_sweep_summary.png)
