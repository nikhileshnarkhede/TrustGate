# Sweep report: `banking77_cardinality`

Base config: `configs/banking77_laya_en.yaml`. 7 variants.

## Spread across variants

- Accuracy: 0.373 to 0.960 (sd 0.204)
- ECE shipped: 0.036 to 0.495 (sd 0.173)
- ECE refit: 0.041 to 0.106 (sd 0.024)
- Refit temperature: 1.100 to 2.268 (sd 0.419)
- AUROC(correct), max_prob: 0.697 to 0.908 (sd 0.075)
- Under-confident as shipped (mean confidence < accuracy) in **1 of 7** variants.
- Coverage at 95% accuracy: point 0.001 to 0.995 (sd 0.350); risk-controlled 0.000 to 0.885 (sd 0.359).

## Per variant

| variant | accuracy | conf_minus_acc_shipped | ece_shipped | ece_refit | T_refit | auroc_maxprob | ood_auroc | cov95_point | acc95_point | cov95_rc | acc95_rc | tokens_per_option_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k77 | 0.373 | 0.495 | 0.495 | 0.106 | 1.960 | 0.697 | n/a | 0.001 | 1.000 | 0.000 | n/a | 4.000 |
| k5_s0 | 0.960 | -0.049 | 0.071 | 0.041 | 1.119 | 0.908 | 0.921 | 0.995 | 0.965 | 0.885 | 0.972 | n/a |
| k10_s0 | 0.828 | 0.074 | 0.090 | 0.073 | 1.343 | 0.848 | 0.810 | 0.593 | 0.970 | 0.000 | n/a | n/a |
| k10_s1 | 0.880 | 0.015 | 0.036 | 0.041 | 1.100 | 0.885 | 0.822 | 0.820 | 0.960 | 0.685 | 0.974 | n/a |
| k10_s2 | 0.785 | 0.090 | 0.098 | 0.064 | 1.492 | 0.874 | 0.853 | 0.502 | 0.965 | 0.000 | n/a | n/a |
| k20_s0 | 0.794 | 0.170 | 0.171 | 0.069 | 1.904 | 0.820 | 0.771 | 0.411 | 0.954 | 0.000 | n/a | n/a |
| k40_s0 | 0.464 | 0.436 | 0.438 | 0.102 | 2.268 | 0.724 | 0.643 | 0.001 | 1.000 | 0.000 | n/a | 4.000 |

## Figures

![fig_sweep_summary.png](figures/fig_sweep_summary.png)
