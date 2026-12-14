# Hillstrom MineThatData e-mail campaign: experiment analysis

Source: https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html

- history_segment is a binned copy of history and is not used as a feature.
- zip_code spells 'Surburban' as in the original file.

64,000 units; arms: Mens E-Mail 21,307, Womens E-Mail 21,387, No E-Mail 21,306. 9 covariates after encoding. Missing cells 0 in 0 columns. Duplicate rows 6,562 (10.3%).

## Design checks

| Check | Result |
|---|---|
| Sample ratio vs design split | Mens E-Mail 0.33292 vs 0.3333, Womens E-Mail 0.33417 vs 0.3333, No E-Mail 0.33291 vs 0.3333; chi2 0.2 (df 2), p = 0.9: no mismatch |
| Balance, Mens E-Mail vs No E-Mail | max abs SMD 0.0117 (zip_code=Surburban); 0 of 9 covariates beyond 4.0 SE; 0 beyond SMD 0.1 |
| Balance within primary outcome = 0 (n 36,457) | max abs SMD 0.0162 (recency); 0 beyond 4.0 SE |
| Balance within primary outcome = 1 (n 6,156) | max abs SMD 0.1028 (newbie); 0 beyond 4.0 SE |
| Propensity ROC AUC, Mens E-Mail vs No E-Mail | 0.5019 (0.5 under randomisation) |
| Balance, Womens E-Mail vs No E-Mail | max abs SMD 0.0086 (mens); 0 of 9 covariates beyond 4.0 SE; 0 beyond SMD 0.1 |
| Balance within primary outcome = 0 (n 37,193) | max abs SMD 0.0317 (womens); 0 beyond 4.0 SE |
| Balance within primary outcome = 1 (n 5,500) | max abs SMD 0.2073 (mens); 3 beyond 4.0 SE |
| Propensity ROC AUC, Womens E-Mail vs No E-Mail | 0.4981 (0.5 under randomisation) |

Largest imbalances, Mens E-Mail vs No E-Mail:

| Covariate | mean treated | mean control | SMD | z |
|---|---|---|---|---|
| zip_code=Surburban | 0.4459 | 0.4518 | -0.0117 | -1.2 |
| channel=Web | 0.4454 | 0.4399 | +0.0110 | +1.1 |
| channel=Phone | 0.4337 | 0.4378 | -0.0083 | -0.9 |
| history | 242.8359 | 240.8827 | +0.0076 | +0.8 |
| womens | 0.5514 | 0.5476 | +0.0076 | +0.8 |
| recency | 5.7736 | 5.7497 | +0.0068 | +0.7 |
| mens | 0.5509 | 0.5532 | -0.0046 | -0.5 |
| zip_code=Urban | 0.4019 | 0.4009 | +0.0020 | +0.2 |
| newbie | 0.5015 | 0.5020 | -0.0009 | -0.1 |

Largest imbalances, Womens E-Mail vs No E-Mail:

| Covariate | mean treated | mean control | SMD | z |
|---|---|---|---|---|
| mens | 0.5489 | 0.5532 | -0.0086 | -0.9 |
| channel=Phone | 0.4420 | 0.4378 | +0.0086 | +0.9 |
| history | 242.5366 | 240.8827 | +0.0065 | +0.7 |
| recency | 5.7678 | 5.7497 | +0.0052 | +0.5 |
| channel=Web | 0.4374 | 0.4399 | -0.0051 | -0.5 |
| womens | 0.5501 | 0.5476 | +0.0049 | +0.5 |
| newbie | 0.5032 | 0.5020 | +0.0026 | +0.3 |
| zip_code=Urban | 0.4001 | 0.4009 | -0.0018 | -0.2 |
| zip_code=Surburban | 0.4512 | 0.4518 | -0.0011 | -0.1 |

## Effects

Holm-adjusted p-values cover 6 (arm, outcome) comparisons per estimator.

### Mens E-Mail vs No E-Mail: visit (binary)

Control 0.10617, treated 0.18276.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +7.659 pp | [+6.995 pp, +8.323 pp] | +72.1% | [+64.0%, +80.6%] | <1e-4 | <1e-4 | 1.00 |
| Regression adjustment (ANCOVA) | +7.606 pp | [+6.952 pp, +8.260 pp] | +71.6% | [+65.5%, +77.8%] | <1e-4 | <1e-4 | 0.99 |
| CUPAC | +7.619 pp | [+6.963 pp, +8.275 pp] | +71.8% | [+65.6%, +77.9%] | <1e-4 | <1e-4 | 0.99 |
| Doubly robust (AIPW) | +7.576 pp | [+6.912 pp, +8.239 pp] | +71.4% | [+65.1%, +77.6%] | <1e-4 | <1e-4 | 1.00 |

### Mens E-Mail vs No E-Mail: conversion (binary)

Control 0.00573, treated 0.01253.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +0.681 pp | [+0.500 pp, +0.861 pp] | +118.8% | [+76.8%, +170.9%] | <1e-4 | <1e-4 | 1.00 |
| Regression adjustment (ANCOVA) | +0.677 pp | [+0.497 pp, +0.858 pp] | +118.3% | [+86.8%, +149.8%] | <1e-4 | <1e-4 | 1.00 |
| CUPAC | +0.680 pp | [+0.499 pp, +0.860 pp] | +118.7% | [+87.2%, +150.2%] | <1e-4 | <1e-4 | 1.00 |
| Doubly robust (AIPW) | +0.664 pp | [+0.481 pp, +0.846 pp] | +115.9% | [+84.1%, +147.8%] | <1e-4 | <1e-4 | 1.01 |

### Mens E-Mail vs No E-Mail: spend (continuous)

Control 0.65279, treated 1.42262.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +0.7698 | [+0.4851, +1.0545] | +117.9% | [+62.8%, +191.6%] | <1e-4 | <1e-4 | 1.00 |
| Regression adjustment (ANCOVA) | +0.7669 | [+0.4826, +1.0512] | +117.5% | [+73.9%, +161.0%] | <1e-4 | <1e-4 | 1.00 |
| CUPAC | +0.7693 | [+0.4846, +1.0540] | +117.8% | [+74.2%, +161.5%] | <1e-4 | <1e-4 | 1.00 |
| Doubly robust (AIPW) | +0.7567 | [+0.4661, +1.0472] | +115.9% | [+71.4%, +160.4%] | <1e-4 | <1e-4 | 1.02 |

### Womens E-Mail vs No E-Mail: visit (binary)

Control 0.10617, treated 0.15140.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +4.523 pp | [+3.889 pp, +5.157 pp] | +42.6% | [+35.6%, +50.0%] | <1e-4 | <1e-4 | 1.00 |
| Regression adjustment (ANCOVA) | +4.541 pp | [+3.915 pp, +5.166 pp] | +42.8% | [+36.9%, +48.7%] | <1e-4 | <1e-4 | 0.99 |
| CUPAC | +4.533 pp | [+3.906 pp, +5.160 pp] | +42.7% | [+36.8%, +48.6%] | <1e-4 | <1e-4 | 0.99 |
| Doubly robust (AIPW) | +4.573 pp | [+3.940 pp, +5.207 pp] | +43.1% | [+37.1%, +49.0%] | <1e-4 | <1e-4 | 1.00 |

### Womens E-Mail vs No E-Mail: conversion (binary)

Control 0.00573, treated 0.00884.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +0.311 pp | [+0.150 pp, +0.472 pp] | +54.3% | [+23.0%, +93.6%] | 0.00016 | 0.00031 | 1.00 |
| Regression adjustment (ANCOVA) | +0.311 pp | [+0.150 pp, +0.472 pp] | +54.4% | [+26.2%, +82.5%] | 0.00015 | 0.0003 | 1.00 |
| CUPAC | +0.311 pp | [+0.150 pp, +0.473 pp] | +54.4% | [+26.2%, +82.5%] | 0.00015 | 0.00031 | 1.00 |
| Doubly robust (AIPW) | +0.313 pp | [+0.150 pp, +0.475 pp] | +54.6% | [+26.2%, +83.0%] | 0.00016 | 0.00033 | 1.01 |

### Womens E-Mail vs No E-Mail: spend (continuous)

Control 0.65279, treated 1.07720.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +0.4244 | [+0.1690, +0.6799] | +65.0% | [+21.8%, +123.6%] | 0.0011 | 0.0011 | 1.00 |
| Regression adjustment (ANCOVA) | +0.4246 | [+0.1694, +0.6799] | +65.0% | [+26.0%, +104.1%] | 0.0011 | 0.0011 | 1.00 |
| CUPAC | +0.4239 | [+0.1684, +0.6793] | +64.9% | [+25.8%, +104.1%] | 0.0011 | 0.0011 | 1.00 |
| Doubly robust (AIPW) | +0.4281 | [+0.1707, +0.6856] | +65.6% | [+26.1%, +105.0%] | 0.0011 | 0.0011 | 1.01 |

## Power (80 %, two-sided alpha 0.05)

| Comparison | Outcome | Control mean | MDE at this n (abs / rel) | n for +1 % | n for +2 % | n for +5 % | n for +10 % |
|---|---|---|---|---|---|---|---|
| Mens E-Mail vs No E-Mail | visit | 0.10617 | +0.836 pp / +7.9% | 2,643,220 | 660,805 | 105,729 | 26,433 |
| Mens E-Mail vs No E-Mail | conversion | 0.00573 | +0.205 pp / +35.8% | 54,514,974 | 13,628,744 | 2,180,599 | 545,150 |
| Mens E-Mail vs No E-Mail | spend | 0.65279 | +0.3145 / +48.2% | – | – | – | – |
| Womens E-Mail vs No E-Mail | visit | 0.10617 | +0.835 pp / +7.9% | 2,643,230 | 660,808 | 105,730 | 26,433 |
| Womens E-Mail vs No E-Mail | conversion | 0.00573 | +0.205 pp / +35.7% | 54,515,170 | 13,628,793 | 2,180,607 | 545,152 |
| Womens E-Mail vs No E-Mail | spend | 0.65279 | +0.3142 / +48.1% | – | – | – | – |

Run: ML steps on, 3-fold cross-fitting, seed 42; timings (s): {'checks': 0.0, 'arm:Mens E-Mail': 15.2, 'arm:Womens E-Mail': 128.2, 'total': 143.4}.
