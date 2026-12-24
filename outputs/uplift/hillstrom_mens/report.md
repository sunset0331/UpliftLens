# Uplift: hillstrom, Mens E-Mail vs control, outcome visit

Trained on 29,829 users, judged on 12,784 held-out users (50 % treated), 9 features. Brackets are 1000-draw Poisson-bootstrap 95 % intervals.

Treating everyone in the test set: 18.27% vs 10.62%, an uplift of **+7.65 pp** [+6.44, +8.86].

## How well each model ranks users by uplift

AUUC and Qini: 0 is random targeting, 1 a perfect ranking. Uplift@k: treated minus control response rate among the top k % of users by the model's score, in percentage points.

| Model | AUUC | Qini | uplift@10 % | uplift@20 % | uplift@30 % | Qini − response model |
|---|---|---|---|---|---|---|
| Response model (baseline) | 0.018 [0.005, 0.032] | 0.035 [0.009, 0.060] | +13.15 [+8.31, +17.47] | +10.93 [+7.81, +14.19] | +10.61 [+8.05, +13.13] | – |
| S-learner | 0.002 [-0.012, 0.016] | 0.003 [-0.026, 0.030] | +9.19 [+4.77, +13.47] | +9.28 [+6.22, +12.33] | +8.58 [+6.03, +10.90] | [-0.059, -0.002] |
| T-learner | 0.005 [-0.011, 0.018] | 0.009 [-0.022, 0.036] | +10.22 [+5.78, +14.63] | +8.63 [+5.51, +11.71] | +8.35 [+5.89, +10.75] | [-0.051, +0.001] |
| X-learner | 0.000 [-0.014, 0.014] | -0.001 [-0.029, 0.026] | +9.11 [+4.32, +13.52] | +9.94 [+6.81, +13.04] | +7.86 [+5.42, +10.41] | [-0.063, -0.009] |
| DR-learner | -0.007 [-0.022, 0.007] | -0.016 [-0.043, 0.011] | +3.82 [-0.29, +8.27] | +6.69 [+3.95, +9.60] | +6.58 [+4.57, +9.21] | [-0.082, -0.020] |

## Observed uplift by tenth of the ranking (T-learner, the best uplift model by Qini)

Treated share is a check on each tenth: in a randomised slice it stays near the test set's 50%. A tenth far from it compares users who differ before treatment, so its uplift is not an effect of the campaign. Marked ⚠: more than 5 points and more than 4 standard errors away.

| Tenth | Users | Treated share | Mean predicted uplift | Treated rate | Control rate | Observed uplift (pp) |
|---|---|---|---|---|---|---|
| 1 | 1,279 | 48.2% | +15.61 | 24.51% | 14.33% | +10.18 ± 4.32 |
| 2 | 1,279 | 52.0% | +11.59 | 19.85% | 12.54% | +7.31 ± 4.01 |
| 3 | 1,279 | 50.6% | +9.90 | 18.39% | 10.44% | +7.95 ± 3.82 |
| 4 | 1,279 | 47.5% | +8.77 | 18.45% | 11.76% | +6.70 ± 3.93 |
| 5 | 1,278 | 50.8% | +7.81 | 16.95% | 7.79% | +9.16 ± 3.57 |
| 6 | 1,278 | 51.3% | +6.93 | 15.55% | 8.68% | +6.87 ± 3.55 |
| 7 | 1,278 | 50.9% | +6.03 | 12.31% | 9.39% | +2.91 ± 3.40 |
| 8 | 1,278 | 49.0% | +5.06 | 17.57% | 7.21% | +10.36 ± 3.58 |
| 9 | 1,278 | 51.6% | +3.85 | 19.27% | 10.50% | +8.77 ± 3.86 |
| 10 | 1,278 | 48.3% | +0.70 | 20.26% | 13.31% | +6.95 ± 4.09 |

## For whom: top vs bottom tenth of the T-learner ranking

| Feature | Top 10 % mean | Bottom 10 % mean | All users | Standardised difference |
|---|---|---|---|---|
| newbie | 0.66 | 0.264 | 0.499 | +0.79 |
| history | 417 | 251 | 240 | +0.65 |
| mens | 0.705 | 0.468 | 0.548 | +0.48 |
| womens | 0.768 | 0.541 | 0.553 | +0.46 |
| recency | 3.61 | 5.11 | 5.76 | -0.43 |
| zip_code=Surburban | 0.338 | 0.49 | 0.445 | -0.31 |
| zip_code=Urban | 0.456 | 0.329 | 0.404 | +0.26 |
| channel=Web | 0.493 | 0.531 | 0.445 | -0.08 |
| channel=Phone | 0.307 | 0.308 | 0.434 | -0.00 |

## Sensitivity: test users weighted by inverse propensity

A propensity model fitted on the training users separates treated from control test users with AUC 0.497 (0.5 = indistinguishable). Weighted metrics:

| Model | Qini | uplift@10 % | uplift@30 % |
|---|---|---|---|
| Response model (baseline) | 0.035 [0.006, 0.062] | +13.13 [+8.16, +17.88] | +10.58 [+7.83, +13.14] |
| S-learner | 0.003 [-0.025, 0.031] | +9.04 [+4.76, +13.54] | +8.53 [+6.29, +10.88] |
| T-learner | 0.009 [-0.016, 0.035] | +10.24 [+6.35, +14.26] | +8.33 [+5.96, +10.83] |
| X-learner | -0.000 [-0.025, 0.028] | +9.07 [+4.60, +13.26] | +7.82 [+5.45, +10.09] |
| DR-learner | -0.016 [-0.045, 0.009] | +3.73 [-0.58, +8.42] | +6.61 [+4.29, +8.90] |

Fit time (s): {'response': 0.2, 's_learner': 0.3, 't_learner': 0.2, 'x_learner': 0.7, 'dr_learner': 0.6}.
