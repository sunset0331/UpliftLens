# Criteo Uplift v2.1 (display ads): experiment analysis

Source: https://ailab.criteo.com/criteo-uplift-prediction-dataset/ (Kaggle: arashnic/uplift-modeling)

- Features are randomly projected; their meaning is unknown.
- The file was sub-sampled non-uniformly for privacy, so its effect sizes are not Criteo's true incrementality.

13,979,592 units; arms: treatment 11,882,655, control 2,096,937. 12 covariates after encoding. Missing cells 0 in 0 columns. Duplicate rows 1,259,545 (9.0%).

## Design checks

| Check | Result |
|---|---|
| Sample ratio vs design split | treatment 0.85000 vs 0.8500, control 0.15000 vs 0.1500; chi2 0.0 (df 1), p = 1: no mismatch |
| Sample ratio vs documented split | treatment 0.85000 vs 0.8460, control 0.15000 vs 0.1540; chi2 1716.9 (df 1), p = <1e-4: **mismatch** |
| Balance, treatment vs control | max abs SMD 0.0488 (f3); 12 of 12 covariates beyond 4.0 SE; 0 beyond SMD 0.1 |
| Balance within primary outcome = 0 (n 13,322,663) | max abs SMD 0.0239 (f3); 6 beyond 4.0 SE |
| Balance within primary outcome = 1 (n 656,929) | max abs SMD 0.2501 (f3); 11 beyond 4.0 SE |
| Propensity ROC AUC, treatment vs control | 0.5105 (0.5 under randomisation) |

Largest imbalances, treatment vs control:

| Covariate | mean treated | mean control | SMD | z |
|---|---|---|---|---|
| f3 | 4.1694 | 4.2328 | -0.0488 | -65.2 |
| f6 | -4.1828 | -3.9999 | -0.0404 | -54.0 |
| f5 | 4.0266 | 4.0393 | -0.0306 | -40.8 |
| f9 | 16.0526 | 15.8863 | +0.0240 | +32.0 |
| f1 | 10.0703 | 10.0679 | +0.0240 | +32.0 |
| f8 | 3.9334 | 3.9347 | -0.0224 | -29.9 |
| f7 | 5.1056 | 5.0803 | +0.0213 | +28.4 |
| f10 | 5.3337 | 5.3319 | +0.0106 | +14.1 |
| f4 | 10.3392 | 10.3365 | +0.0080 | +10.6 |
| f0 | 19.6148 | 19.6517 | -0.0069 | -9.2 |
| f2 | 8.4463 | 8.4482 | -0.0062 | -8.3 |
| f11 | -0.1710 | -0.1709 | -0.0052 | -6.9 |

## Effects

Holm-adjusted p-values cover 2 (arm, outcome) comparisons per estimator.

### treatment vs control: visit (binary)

Control 0.03820, treated 0.04854.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +1.034 pp | [+1.006 pp, +1.063 pp] | +27.1% | [+26.2%, +28.0%] | <1e-4 | <1e-4 | 1.00 |
| Regression adjustment (ANCOVA) | +0.698 pp | [+0.673 pp, +0.723 pp] | +18.3% | [+17.6%, +18.9%] | <1e-4 | <1e-4 | 0.86 |
| CUPAC | +0.635 pp | [+0.612 pp, +0.659 pp] | +16.6% | [+16.0%, +17.3%] | <1e-4 | <1e-4 | 0.83 |
| Doubly robust (AIPW) | +0.747 pp | [+0.722 pp, +0.772 pp] | +19.6% | [+18.9%, +20.2%] | <1e-4 | <1e-4 | 0.87 |

### treatment vs control: conversion (binary)

Control 0.00194, treated 0.00309.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +0.115 pp | [+0.108 pp, +0.122 pp] | +59.4% | [+54.4%, +64.7%] | <1e-4 | <1e-4 | 1.00 |
| Regression adjustment (ANCOVA) | +0.092 pp | [+0.085 pp, +0.098 pp] | +47.3% | [+44.0%, +50.5%] | <1e-4 | <1e-4 | 0.94 |
| CUPAC | +0.090 pp | [+0.083 pp, +0.096 pp] | +46.2% | [+42.9%, +49.4%] | <1e-4 | <1e-4 | 0.93 |
| Doubly robust (AIPW) | +0.100 pp | [+0.093 pp, +0.107 pp] | +51.6% | [+48.2%, +55.1%] | <1e-4 | <1e-4 | 0.99 |

## Non-compliance: assignment vs exposure

### visit

| Quantity | Estimate | 95 % CI |
|---|---|---|
| Exposure rate among treated (compliance) | 0.0360 | |
| Effect of assignment (ITT) | +1.034 pp | [+1.006 pp, +1.063 pp] |
| Effect of exposure (LATE, Wald) | +28.700 pp | [+27.911 pp, +29.488 pp] |
| Effect of exposure (LATE, AIPW-adjusted) | +21.204 pp | [+20.498 pp, +21.911 pp] |
| Naive: exposed vs control (selection-biased) | +37.634 pp | |
| Naive: exposed vs unexposed treated (selection-biased) | +37.968 pp | |

### conversion

| Quantity | Estimate | 95 % CI |
|---|---|---|
| Exposure rate among treated (compliance) | 0.0360 | |
| Effect of assignment (ITT) | +0.115 pp | [+0.108 pp, +0.122 pp] |
| Effect of exposure (LATE, Wald) | +3.196 pp | [+3.010 pp, +3.383 pp] |
| Effect of exposure (LATE, AIPW-adjusted) | +2.839 pp | [+2.650 pp, +3.028 pp] |
| Naive: exposed vs control (selection-biased) | +5.185 pp | |
| Naive: exposed vs unexposed treated (selection-biased) | +5.259 pp | |


## Power (80 %, two-sided alpha 0.05)

| Comparison | Outcome | Control mean | MDE at this n (abs / rel) | n for +1 % | n for +2 % | n for +5 % | n for +10 % |
|---|---|---|---|---|---|---|---|
| treatment vs control | visit | 0.03820 | +0.040 pp / +1.1% | 15,499,151 | 3,874,788 | 619,967 | 154,992 |
| treatment vs control | conversion | 0.00194 | +0.009 pp / +4.8% | 317,098,405 | 79,274,602 | 12,683,937 | 3,170,985 |

Run: ML steps on, 3-fold cross-fitting, seed 42; timings (s): {'checks': 31.9, 'arm:treatment': 3416.9, 'total': 3448.8}.
