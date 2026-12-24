# Uplift: lenta, test vs control, outcome response_att

Trained on 480,920 users, judged on 206,109 held-out users (75 % treated), 274 features. Brackets are 500-draw Poisson-bootstrap 95 % intervals.

Treating everyone in the test set: 11.01% vs 10.26%, an uplift of **+0.76 pp** [+0.45, +1.06].

## How well each model ranks users by uplift

AUUC and Qini: 0 is random targeting, 1 a perfect ranking. Uplift@k: treated minus control response rate among the top k % of users by the model's score, in percentage points.

| Model | AUUC | Qini | uplift@10 % | uplift@20 % | uplift@30 % | Qini − response model |
|---|---|---|---|---|---|---|
| Response model (baseline) | 0.003 [-0.003, 0.008] | 0.005 [-0.005, 0.015] | +0.56 [-1.00, +2.20] | +1.02 [-0.04, +2.00] | +1.01 [+0.22, +1.82] | – |
| S-learner | 0.003 [-0.003, 0.009] | 0.005 [-0.005, 0.016] | +1.31 [-0.13, +2.78] | +1.30 [+0.38, +2.25] | +0.94 [+0.12, +1.67] | [-0.010, +0.010] |
| T-learner | 0.005 [-0.002, 0.011] | 0.009 [-0.003, 0.021] | +2.29 [+0.91, +3.80] | +1.43 [+0.48, +2.39] | +1.23 [+0.53, +1.96] | [-0.008, +0.017] |
| X-learner | 0.001 [-0.005, 0.007] | 0.001 [-0.010, 0.012] | +1.28 [-0.08, +2.73] | +0.96 [-0.02, +1.92] | +0.83 [+0.13, +1.54] | [-0.017, +0.008] |
| DR-learner | -0.002 [-0.007, 0.004] | -0.003 [-0.013, 0.008] | +0.78 [-0.69, +1.99] | +0.86 [-0.06, +1.75] | +0.76 [+0.11, +1.48] | [-0.021, +0.005] |

## Observed uplift by tenth of the ranking (T-learner, the best uplift model by Qini)

Treated share is a check on each tenth: in a randomised slice it stays near the test set's 75%. A tenth far from it compares users who differ before treatment, so its uplift is not an effect of the campaign. Marked ⚠: more than 5 points and more than 4 standard errors away.

| Tenth | Users | Treated share | Mean predicted uplift | Treated rate | Control rate | Observed uplift (pp) |
|---|---|---|---|---|---|---|
| 1 | 20,611 | 75.7% | +6.47 | 28.47% | 26.18% | +2.29 ± 1.41 |
| 2 | 20,611 | 75.4% | +2.36 | 14.75% | 14.27% | +0.48 ± 1.11 |
| 3 | 20,611 | 75.1% | +1.27 | 9.29% | 8.64% | +0.64 ± 0.89 |
| 4 | 20,611 | 74.7% | +0.73 | 6.98% | 6.46% | +0.52 ± 0.78 |
| 5 | 20,611 | 74.6% | +0.40 | 5.27% | 4.78% | +0.49 ± 0.68 |
| 6 | 20,611 | 75.0% | +0.15 | 4.45% | 3.98% | +0.47 ± 0.63 |
| 7 | 20,611 | 74.9% | -0.03 | 3.53% | 3.62% | -0.09 ± 0.59 |
| 8 | 20,611 | 74.6% | -0.26 | 5.40% | 4.94% | +0.46 ± 0.69 |
| 9 | 20,611 | 75.2% | -0.86 | 9.86% | 9.11% | +0.75 ± 0.92 |
| 10 | 20,610 | 75.6% | -3.89 | 21.80% | 21.56% | +0.25 ± 1.31 |

## For whom: top vs bottom tenth of the T-learner ranking

| Feature | Top 10 % mean | Bottom 10 % mean | All users | Standardised difference |
|---|---|---|---|---|
| cheque_count_12m_g41 | 14.4 | 9.42 | 5.52 | +0.51 |
| cheque_count_6m_g41 | 6.72 | 4.44 | 2.47 | +0.45 |
| cheque_count_12m_g48 | 13.6 | 10 | 5.72 | +0.37 |
| cheque_count_6m_g48 | 7.04 | 5.34 | 2.92 | +0.32 |
| cheque_count_12m_g38 | 11.7 | 9.07 | 4.77 | +0.29 |
| k_var_days_between_visits_1m | 0.539 | 0.449 | 0.195 | +0.28 |
| k_var_sku_price_3m_g41 | 0.342 | 0.276 | 0.187 | +0.28 |
| sale_count_12m_g54 | 35.8 | 27.8 | 14.8 | +0.26 |
| children | 0.525 | 0.751 | 0.622 | -0.26 |
| cheque_count_6m_g40 | 10.9 | 8.33 | 4.2 | +0.25 |

## Sensitivity: test users weighted by inverse propensity

A propensity model fitted on the training users separates treated from control test users with AUC 0.511 (0.5 = indistinguishable). Weighted metrics:

| Model | Qini | uplift@10 % | uplift@30 % |
|---|---|---|---|
| Response model (baseline) | 0.008 [-0.002, 0.017] | +0.57 [-0.90, +2.09] | +1.06 [+0.36, +1.83] |
| S-learner | 0.005 [-0.004, 0.014] | +1.23 [-0.16, +2.58] | +0.88 [+0.21, +1.48] |
| T-learner | 0.010 [-0.002, 0.021] | +2.30 [+0.94, +3.66] | +1.13 [+0.47, +1.74] |
| X-learner | 0.002 [-0.008, 0.013] | +1.38 [+0.04, +2.66] | +0.78 [+0.00, +1.51] |
| DR-learner | -0.002 [-0.013, 0.008] | +0.76 [-0.72, +2.01] | +0.66 [-0.04, +1.28] |

Fit time (s): {'response': 86.1, 's_learner': 149.3, 't_learner': 109.2, 'x_learner': 244.5, 'dr_learner': 223.8}.
