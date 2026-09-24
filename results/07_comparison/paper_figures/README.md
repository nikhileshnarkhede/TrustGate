# Paper figures

## Fig 2: direction of miscalibration as shipped

![fig2](./fig2_temperature_direction.png)

Correction = T_refit / T_shipped, where T_refit is fitted on each configuration's calibration split. Below 1: the shipped probabilities are under-confident; above 1: over-confident.

| block | configurations | under-confident | over-confident | correction range |
|---|---|---|---|---|
| Laya (EN) | CLINC150 | prompt wording and option order | 16 | 15 | 1 | 0.53 to 1.40 |
| Laya (EN) | Banking77 | number of options K | 7 | 1 | 6 | 0.64 to 4.54 |
| Laya (multilingual) | MASSIVE | languages, high to low resource | 11 | 0 | 11 | 1.39 to 3.80 |
| Laya (EN checkpoint) | MASSIVE | 1 | 0 | 1 | 1.43 to 1.43 |
| Qwen3-8B (exact scores) | all datasets | 9 | 0 | 9 | 3.22 to 4.81 |