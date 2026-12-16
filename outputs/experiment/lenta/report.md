# Lenta SMS campaign (BigTarget hackathon): experiment analysis

Source: https://github.com/maks-sh/scikit-uplift-data (lenta-v1)

- 153 of 195 columns have missing values (up to 72 %); handled with mean imputation plus indicators.
- response_sms and response_viber (share of responses to previous SMS / Viber campaigns) are the most imbalanced covariates (test customers have fewer zero-response histories). They may reflect earlier campaign assignment, so they are excluded from the adjustment set and used only in a sensitivity estimate.

687,029 units; arms: test 515,892, control 171,137. 276 covariates after encoding. Missing cells 25,639,469 in 153 columns. Duplicate rows 0 (0.0%).

Adjustment uses 274 covariates; excluded as possibly affected by earlier assignment: response_sms, response_viber (sensitivity row includes them).

## Design checks

| Check | Result |
|---|---|
| Sample ratio vs design split | test 0.75090 vs 0.7500, control 0.24910 vs 0.2500; chi2 3.0 (df 1), p = 0.084: no mismatch |
| Balance, test vs control | max abs SMD 0.1967 (response_sms); 96 of 276 covariates beyond 4.0 SE; 1 beyond SMD 0.1 |
| Balance within primary outcome = 0 (n 612,661) | max abs SMD 0.1949 (response_sms); 45 beyond 4.0 SE |
| Balance within primary outcome = 1 (n 74,368) | max abs SMD 0.2078 (response_sms); 2 beyond 4.0 SE |
| Propensity ROC AUC, test vs control | 0.5125 (0.5 under randomisation) |
| Propensity ROC AUC incl. suspect covariates | 0.5603 |

Largest imbalances, test vs control:

| Covariate | mean treated | mean control | SMD | z |
|---|---|---|---|---|
| response_sms | 0.8004 | 0.7268 | +0.1967 | +70.5 |
| response_viber | 0.2761 | 0.2511 | +0.0681 | +24.4 |
| gender=М | 0.3519 | 0.3645 | -0.0263 | -9.4 |
| gender=Ж | 0.6340 | 0.6216 | +0.0255 | +9.2 |
| crazy_purchases_cheque_count_12m | 2.5204 | 2.4063 | +0.0249 | +8.9 |
| crazy_purchases_goods_count_12m | 4.2438 | 4.0377 | +0.0244 | +8.8 |
| crazy_purchases_cheque_count_6m | 1.0788 | 1.0293 | +0.0232 | +8.3 |
| crazy_purchases_cheque_count_3m | 0.5851 | 0.5569 | +0.0216 | +7.7 |
| crazy_purchases_goods_count_6m | 1.7949 | 1.7104 | +0.0211 | +7.6 |
| age | 43.8155 | 43.5152 | +0.0204 | +7.3 |
| promo_share_15d | 0.2846 | 0.2781 | +0.0187 | +6.7 |
| mean_discount_depth_15d | 0.2959 | 0.2893 | +0.0183 | +6.6 |

## Effects

Holm-adjusted p-values cover 1 (arm, outcome) comparisons per estimator.

### test vs control: response_att (binary)

Control 0.10258, treated 0.11013.

| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |
|---|---|---|---|---|---|---|---|
| Unadjusted difference | +0.755 pp | [+0.587 pp, +0.922 pp] | +7.4% | [+5.7%, +9.1%] | <1e-4 | <1e-4 | 1.00 |
| Regression adjustment (ANCOVA) | +0.601 pp | [+0.447 pp, +0.755 pp] | +5.9% | [+4.4%, +7.4%] | <1e-4 | <1e-4 | 0.92 |
| CUPAC | +0.582 pp | [+0.429 pp, +0.735 pp] | +5.7% | [+4.2%, +7.2%] | <1e-4 | <1e-4 | 0.92 |
| Doubly robust (AIPW) | +0.593 pp | [+0.438 pp, +0.748 pp] | +5.8% | [+4.3%, +7.3%] | <1e-4 | <1e-4 | 0.93 |
| Sensitivity: ANCOVA incl. suspect covariates | +0.644 pp | [+0.489 pp, +0.800 pp] | +6.3% | [+4.8%, +7.8%] | <1e-4 | – | 0.93 |

## Power (80 %, two-sided alpha 0.05)

| Comparison | Outcome | Control mean | MDE at this n (abs / rel) | n for +1 % | n for +2 % | n for +5 % | n for +10 % |
|---|---|---|---|---|---|---|---|
| test vs control | response_att | 0.10258 | +0.237 pp / +2.3% | 3,671,087 | 917,772 | 146,844 | 36,711 |

Run: ML steps on, 3-fold cross-fitting, seed 42; timings (s): {'checks': 24.5, 'arm:test': 1233.2, 'total': 1257.7}.
