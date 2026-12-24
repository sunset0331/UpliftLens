# Uplift: hillstrom, Womens E-Mail vs control, outcome visit

Trained on 29,885 users, judged on 12,808 held-out users (50 % treated), 9 features. Brackets are 1000-draw Poisson-bootstrap 95 % intervals.

Treating everyone in the test set: 15.13% vs 10.62%, an uplift of **+4.51 pp** [+3.35, +5.67].

## How well each model ranks users by uplift

AUUC and Qini: 0 is random targeting, 1 a perfect ranking. Uplift@k: treated minus control response rate among the top k % of users by the model's score, in percentage points.

| Model | AUUC | Qini | uplift@10 % | uplift@20 % | uplift@30 % | Qini − response model |
|---|---|---|---|---|---|---|
| Response model (baseline) | 0.015 [0.002, 0.028] | 0.032 [0.002, 0.058] | +9.46 [+5.00, +14.26] | +7.57 [+4.30, +10.53] | +5.91 [+3.40, +8.59] | – |
| S-learner | 0.023 [0.010, 0.036] | 0.049 [0.021, 0.077] | +4.82 [+0.80, +8.52] | +4.62 [+1.85, +7.23] | +6.38 [+4.41, +8.71] | [-0.011, +0.049] |
| T-learner | 0.017 [0.002, 0.029] | 0.035 [0.005, 0.062] | +5.32 [+1.63, +9.45] | +6.49 [+3.61, +9.10] | +6.27 [+4.15, +8.46] | [-0.020, +0.028] |
| X-learner | 0.025 [0.012, 0.038] | 0.054 [0.024, 0.082] | +6.93 [+2.94, +10.84] | +7.08 [+4.51, +9.66] | +8.11 [+5.94, +10.07] | [-0.007, +0.053] |
| DR-learner | 0.020 [0.007, 0.034] | 0.043 [0.014, 0.072] | +4.32 [+0.43, +8.60] | +7.51 [+4.72, +10.41] | +7.15 [+5.24, +9.51] | [-0.020, +0.046] |

## Observed uplift by tenth of the ranking (X-learner, the best uplift model by Qini)

Treated share is a check on each tenth: in a randomised slice it stays near the test set's 50%. A tenth far from it compares users who differ before treatment, so its uplift is not an effect of the campaign. Marked ⚠: more than 5 points and more than 4 standard errors away.

| Tenth | Users | Treated share | Mean predicted uplift | Treated rate | Control rate | Observed uplift (pp) |
|---|---|---|---|---|---|---|
| 1 | 1,281 | 49.9% | +9.53 | 20.19% | 13.24% | +6.95 ± 4.07 |
| 2 | 1,281 | 49.6% | +7.84 | 17.14% | 9.92% | +7.22 ± 3.73 |
| 3 | 1,281 | 50.6% | +7.13 | 18.06% | 7.90% | +10.16 ± 3.63 |
| 4 | 1,281 | 51.1% | +6.41 | 16.18% | 8.15% | +8.04 ± 3.54 |
| 5 | 1,281 | 48.8% | +4.87 | 15.20% | 10.52% | +4.68 ± 3.67 |
| 6 | 1,281 | 49.2% | +3.65 | 13.33% | 14.29% | -0.95 ± 3.78 |
| 7 | 1,281 | 50.7% | +2.92 | 8.46% | 9.03% | -0.57 ± 3.10 |
| 8 | 1,281 | 48.8% | +2.16 | 13.28% | 8.38% | +4.90 ± 3.40 |
| 9 | 1,280 | 51.6% | +1.13 | 12.88% | 10.65% | +2.23 ± 3.52 |
| 10 | 1,280 | 50.6% | -0.44 | 16.67% | 14.08% | +2.58 ± 3.95 |

## For whom: top vs bottom tenth of the X-learner ranking

| Feature | Top 10 % mean | Bottom 10 % mean | All users | Standardised difference |
|---|---|---|---|---|
| womens | 1 | 0.0914 | 0.552 | +1.83 |
| newbie | 0.645 | 0.0984 | 0.499 | +1.09 |
| mens | 0.432 | 0.968 | 0.545 | -1.08 |
| history | 482 | 269 | 241 | +0.84 |
| zip_code=Urban | 0.413 | 0.131 | 0.404 | +0.57 |
| zip_code=Surburban | 0.486 | 0.58 | 0.445 | -0.19 |
| recency | 5.35 | 4.74 | 5.77 | +0.17 |
| channel=Phone | 0.318 | 0.387 | 0.438 | -0.14 |
| channel=Web | 0.408 | 0.45 | 0.439 | -0.09 |

## Sensitivity: test users weighted by inverse propensity

A propensity model fitted on the training users separates treated from control test users with AUC 0.505 (0.5 = indistinguishable). Weighted metrics:

| Model | Qini | uplift@10 % | uplift@30 % |
|---|---|---|---|
| Response model (baseline) | 0.032 [0.007, 0.055] | +9.56 [+5.47, +13.86] | +5.93 [+3.68, +8.17] |
| S-learner | 0.049 [0.024, 0.078] | +5.00 [+1.12, +8.47] | +6.39 [+4.58, +8.61] |
| T-learner | 0.036 [0.009, 0.064] | +5.46 [+2.02, +9.43] | +6.30 [+4.27, +8.47] |
| X-learner | 0.055 [0.029, 0.086] | +6.97 [+2.83, +10.95] | +8.14 [+5.97, +10.21] |
| DR-learner | 0.043 [0.016, 0.069] | +4.30 [+0.38, +8.41] | +7.14 [+5.03, +9.37] |

Fit time (s): {'response': 0.3, 's_learner': 0.3, 't_learner': 0.3, 'x_learner': 0.8, 'dr_learner': 0.7}.
