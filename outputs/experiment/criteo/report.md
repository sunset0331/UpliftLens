# Criteo Uplift v2.1: experiment analysis

13,979,592 users: 11,882,655 treated, 2,096,937 control. Missing values: 0. Duplicate rows: 1,259,545 (9.0%; 0.00% of visitors, 9.5% of non-visitors).

## Design checks

| Check | Result |
|---|---|
| Sample ratio vs file share 0.85 | observed 0.85000 vs expected 0.85: chi2 0.0, p = 1, no mismatch |
| Sample ratio vs documented share 0.846 | observed 0.85000 vs expected 0.846: chi2 1716.9, p = 0, **mismatch** |
| Covariate balance | max abs SMD 0.0488 (f3); 12 of 12 features beyond 4.0 SE; 0 beyond SMD 0.1 |
| Balance within non-visitors (n 13,322,663) | max abs SMD 0.0239 (f3); 6 of 12 beyond 4.0 SE |
| Balance within visitors (n 656,929) | max abs SMD 0.2501 (f3); 11 of 12 beyond 4.0 SE |
| Propensity model ROC AUC | 0.5105 (0.5 under randomisation) |

| Feature | mean treated | mean control | SMD | z |
|---|---|---|---|---|
| f0 | 19.6148 | 19.6517 | -0.0069 | -9.2 |
| f1 | 10.0703 | 10.0679 | +0.0240 | +32.0 |
| f2 | 8.4463 | 8.4482 | -0.0062 | -8.3 |
| f3 | 4.1694 | 4.2328 | -0.0488 | -65.2 |
| f4 | 10.3392 | 10.3365 | +0.0080 | +10.6 |
| f5 | 4.0266 | 4.0393 | -0.0306 | -40.8 |
| f6 | -4.1828 | -3.9999 | -0.0404 | -54.0 |
| f7 | 5.1056 | 5.0803 | +0.0213 | +28.4 |
| f8 | 3.9334 | 3.9347 | -0.0224 | -29.9 |
| f9 | 16.0526 | 15.8863 | +0.0240 | +32.0 |
| f10 | 5.3337 | 5.3319 | +0.0106 | +14.1 |
| f11 | -0.1710 | -0.1709 | -0.0052 | -6.9 |

## Effect on visit

Control rate 0.03820, treated rate 0.04854.

| Estimator | Absolute effect | 95 % CI | Relative lift | 95 % CI | SE vs unadjusted |
|---|---|---|---|---|---|
| Difference in means | +1.034 pp | [+1.006 pp, +1.063 pp] | +27.1% | [+26.2%, +28.0%] | 1.00 |
| Regression adjustment (ANCOVA) | +0.698 pp | [+0.673 pp, +0.723 pp] | +18.3% | [+17.6%, +18.9%] | 0.86 |
| CUPAC | +0.635 pp | [+0.612 pp, +0.659 pp] | +16.6% | [+16.0%, +17.3%] | 0.83 |
| Doubly robust (AIPW) | +0.747 pp | [+0.722 pp, +0.772 pp] | +19.6% | [+18.9%, +20.2%] | 0.87 |

## Effect on conversion

Control rate 0.00194, treated rate 0.00309.

| Estimator | Absolute effect | 95 % CI | Relative lift | 95 % CI | SE vs unadjusted |
|---|---|---|---|---|---|
| Difference in means | +0.115 pp | [+0.108 pp, +0.122 pp] | +59.4% | [+54.4%, +64.7%] | 1.00 |
| Regression adjustment (ANCOVA) | +0.092 pp | [+0.085 pp, +0.098 pp] | +47.3% | [+44.0%, +50.5%] | 0.94 |
| CUPAC | +0.090 pp | [+0.083 pp, +0.096 pp] | +46.2% | [+42.9%, +49.4%] | 0.93 |
| Doubly robust (AIPW) | +0.100 pp | [+0.093 pp, +0.107 pp] | +51.6% | [+48.2%, +55.1%] | 0.99 |

## Non-compliance: assignment vs exposure

### visit

| Quantity | Estimate | 95 % CI |
|---|---|---|
| Exposure rate among treated (compliance) | 0.0360 | |
| Effect of assignment (ITT) | +1.034 pp | [+1.006 pp, +1.063 pp] |
| Effect of exposure (LATE, Wald) | +28.700 pp | [+27.911 pp, +29.488 pp] |
| Effect of exposure (LATE, AIPW-adjusted) | +21.204 pp | [+20.498 pp, +21.911 pp] |
| Naive: exposed vs control (biased) | +37.634 pp | |
| Naive: exposed vs unexposed treated (biased) | +37.968 pp | |

### conversion

| Quantity | Estimate | 95 % CI |
|---|---|---|
| Exposure rate among treated (compliance) | 0.0360 | |
| Effect of assignment (ITT) | +0.115 pp | [+0.108 pp, +0.122 pp] |
| Effect of exposure (LATE, Wald) | +3.196 pp | [+3.010 pp, +3.383 pp] |
| Effect of exposure (LATE, AIPW-adjusted) | +2.839 pp | [+2.650 pp, +3.028 pp] |
| Naive: exposed vs control (biased) | +5.185 pp | |
| Naive: exposed vs unexposed treated (biased) | +5.259 pp | |

## Power

| Outcome | Control rate | MDE at this n (abs / rel) | n for +1 % | n for +2 % | n for +5 % | n for +10 % |
|---|---|---|---|---|---|---|
| visit | 0.03820 | +0.040 pp / +1.1% | 15,499,151 | 3,874,788 | 619,967 | 154,992 |
| conversion | 0.00194 | +0.009 pp / +4.8% | 317,098,405 | 79,274,602 | 12,683,937 | 3,170,985 |

Run: ML steps on, 3-fold cross-fitting, seed 42; timings (s): {'design_checks': 29.4, 'propensity': 419.8, 'exposure_models': 514.8, 'outcome_visit': 1338.8, 'outcome_conversion': 1117.0, 'total': 3420.4}.
