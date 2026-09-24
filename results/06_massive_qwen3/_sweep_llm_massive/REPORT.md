# Sweep report: `llm_massive`

Base config: `configs/llm/massive_qwen3.yaml`. 6 variants.

## Spread across variants

- Accuracy: 0.449 to 0.825 (sd 0.142)
- ECE shipped: 0.152 to 0.530 (sd 0.138)
- ECE refit: 0.013 to 0.093 (sd 0.029)
- Refit temperature: 2.382 to 4.808 (sd 0.746)
- AUROC(correct), max_prob: 0.579 to 0.861 (sd 0.101)
- Under-confident as shipped (mean confidence < accuracy) in **0 of 6** variants.
- Coverage at 95% accuracy: point 0.000 to 0.661 (sd 0.250); risk-controlled 0.000 to 0.471 (sd 0.175).

## Per variant

| variant | accuracy | conf_minus_acc_shipped | ece_shipped | ece_refit | T_refit | auroc_maxprob | ood_auroc | cov95_point | acc95_point | cov95_rc | acc95_rc | tokens_per_option_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en-US | 0.825 | 0.152 | 0.152 | 0.026 | 3.869 | 0.861 | n/a | 0.661 | 0.945 | 0.471 | 0.975 | n/a |
| de-DE | 0.774 | 0.196 | 0.196 | 0.037 | 3.901 | 0.821 | n/a | 0.480 | 0.951 | 0.000 | n/a | n/a |
| hi-IN | 0.721 | 0.247 | 0.247 | 0.038 | 4.214 | 0.835 | n/a | 0.397 | 0.945 | 0.000 | n/a | n/a |
| km-KH | 0.511 | 0.434 | 0.435 | 0.080 | 4.808 | 0.765 | n/a | 0.145 | 0.949 | 0.000 | n/a | n/a |
| en-US_verbalized | 0.767 | 0.207 | 0.207 | 0.093 | 2.382 | 0.668 | n/a | 0.000 | n/a | 0.000 | n/a | n/a |
| km-KH_verbalized | 0.449 | 0.530 | 0.530 | 0.013 | 4.232 | 0.579 | n/a | 0.000 | n/a | 0.000 | n/a | n/a |

## Per-class accuracy

| variant | social | transport | calendar | play | news | datetime | recommendation | email | iot | general | audio | lists | qa | cooking | takeaway | music | alarm | weather |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en-US | 0.849 | 0.969 | 0.802 | 0.855 | 0.781 | 0.902 | 0.676 | 0.935 | 0.895 | 0.571 | 0.857 | 0.827 | 0.840 | 0.424 | 0.833 | 0.564 | 0.958 | 0.909 |
| de-DE | 0.868 | 0.892 | 0.676 | 0.726 | 0.734 | 0.882 | 0.568 | 0.896 | 0.819 | 0.653 | 0.786 | 0.800 | 0.820 | 0.636 | 0.833 | 0.462 | 0.938 | 0.870 |
| hi-IN | 0.868 | 0.923 | 0.531 | 0.608 | 0.625 | 0.843 | 0.676 | 0.896 | 0.762 | 0.622 | 0.679 | 0.813 | 0.720 | 0.636 | 0.533 | 0.795 | 0.958 | 0.818 |
| km-KH | 0.283 | 0.569 | 0.459 | 0.565 | 0.219 | 0.667 | 0.216 | 0.883 | 0.429 | 0.612 | 0.357 | 0.680 | 0.500 | 0.364 | 0.433 | 0.590 | 0.208 | 0.299 |
| en-US_verbalized | 0.811 | 0.908 | 0.667 | 0.919 | 0.328 | 0.863 | 0.622 | 0.922 | 0.876 | 0.449 | 0.857 | 0.800 | 0.827 | 0.364 | 0.700 | 0.333 | 0.979 | 0.948 |
| km-KH_verbalized | 0.151 | 0.492 | 0.415 | 0.511 | 0.047 | 0.588 | 0.135 | 0.877 | 0.295 | 0.490 | 0.357 | 0.520 | 0.427 | 0.152 | 0.300 | 0.641 | 0.250 | 0.468 |

## Figures

![fig_sweep_summary.png](figures/fig_sweep_summary.png)

![fig_sweep_per_class.png](figures/fig_sweep_per_class.png)
