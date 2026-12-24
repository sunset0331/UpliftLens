# Uplift: criteo, treatment vs control, outcome visit

Trained on 9,785,714 users, judged on 4,193,878 held-out users (85 % treated), 12 features. Brackets are 300-draw Poisson-bootstrap 95 % intervals.

Treating everyone in the test set: 4.85% vs 3.82%, an uplift of **+1.03 pp** [+0.98, +1.09].

## How well each model ranks users by uplift

AUUC and Qini: 0 is random targeting, 1 a perfect ranking. Uplift@k: treated minus control response rate among the top k % of users by the model's score, in percentage points.

| Model | AUUC | Qini | uplift@10 % | uplift@20 % | uplift@30 % | Qini − response model |
|---|---|---|---|---|---|---|
| Response model (baseline) | 0.033 [0.031, 0.035] | 0.084 [0.078, 0.089] | +5.14 [+4.74, +5.51] | +3.79 [+3.53, +4.03] | +2.87 [+2.69, +3.04] | – |
| S-learner | 0.036 [0.033, 0.038] | 0.091 [0.085, 0.096] | +6.45 [+6.05, +6.79] | +3.95 [+3.70, +4.15] | +2.92 [+2.76, +3.09] | [+0.004, +0.010] |
| T-learner | 0.033 [0.031, 0.035] | 0.084 [0.078, 0.089] | +5.95 [+5.54, +6.30] | +3.88 [+3.64, +4.08] | +2.87 [+2.72, +3.02] | [-0.004, +0.006] |
| X-learner | 0.036 [0.034, 0.038] | 0.091 [0.086, 0.096] | +6.40 [+6.03, +6.73] | +3.98 [+3.75, +4.20] | +2.97 [+2.81, +3.12] | [+0.003, +0.011] |
| DR-learner | 0.035 [0.033, 0.037] | 0.089 [0.084, 0.094] | +6.30 [+5.93, +6.64] | +3.94 [+3.70, +4.16] | +2.91 [+2.75, +3.07] | [+0.002, +0.008] |

## Observed uplift by tenth of the ranking (X-learner, the best uplift model by Qini)

Treated share is a check on each tenth: in a randomised slice it stays near the test set's 85%. A tenth far from it compares users who differ before treatment, so its uplift is not an effect of the campaign. Marked ⚠: more than 5 points and more than 4 standard errors away.

| Tenth | Users | Treated share | Mean predicted uplift | Treated rate | Control rate | Observed uplift (pp) |
|---|---|---|---|---|---|---|
| 1 | 419,388 | 86.6% | +6.01 | 27.41% | 21.01% | +6.40 ± 0.37 |
| 2 | 419,388 | 85.0% | +0.76 | 9.39% | 8.70% | +0.69 ± 0.24 |
| 3 | 419,388 | 84.8% | +0.27 | 3.42% | 3.15% | +0.28 ± 0.15 |
| 4 | 419,388 | 84.7% | +0.13 | 1.79% | 1.68% | +0.12 ± 0.11 |
| 5 | 419,388 | 84.6% | +0.08 | 0.52% | 0.45% | +0.07 ± 0.06 |
| 6 | 419,388 | 84.8% | +0.06 | 0.56% | 0.51% | +0.05 ± 0.06 |
| 7 | 419,388 | 82.9% | +0.04 | 0.17% | 0.12% | +0.05 ± 0.03 |
| 8 | 419,388 | 86.5% | +0.04 | 0.10% | 0.07% | +0.04 ± 0.02 |
| 9 | 419,387 | 73.1% ⚠ | +0.04 | 0.07% | 0.05% | +0.02 ± 0.02 |
| 10 | 419,387 | 96.9% ⚠ | -0.04 | 4.04% | 22.71% | -18.67 ± 0.73 |

## For whom: top vs bottom tenth of the X-learner ranking

| Feature | Top 10 % mean | Bottom 10 % mean | All users | Standardised difference |
|---|---|---|---|---|
| f3 | 1.76 | 4.68 | 4.18 | -2.20 |
| f6 | -10.8 | -1.9 | -4.15 | -1.93 |
| f9 | 27.2 | 16.3 | 16 | +1.57 |
| f8 | 3.84 | 3.94 | 3.93 | -1.29 |
| f0 | 16.8 | 22.6 | 19.6 | -1.10 |
| f5 | 3.62 | 4.1 | 4.03 | -1.06 |
| f7 | 5.99 | 4.89 | 5.1 | +0.92 |
| f4 | 10.6 | 10.4 | 10.3 | +0.59 |
| f2 | 8.49 | 8.27 | 8.45 | +0.57 |
| f11 | -0.184 | -0.171 | -0.171 | -0.57 |

## Sensitivity: test users weighted by inverse propensity

A propensity model fitted on the training users separates treated from control test users with AUC 0.510 (0.5 = indistinguishable). Weighted metrics:

| Model | Qini | uplift@10 % | uplift@30 % |
|---|---|---|---|
| Response model (baseline) | 0.069 [0.064, 0.075] | +5.14 [+4.78, +5.58] | +2.31 [+2.14, +2.48] |
| S-learner | 0.073 [0.068, 0.079] | +5.99 [+5.65, +6.34] | +2.33 [+2.17, +2.53] |
| T-learner | 0.066 [0.061, 0.072] | +5.74 [+5.44, +6.15] | +2.24 [+2.07, +2.42] |
| X-learner | 0.072 [0.067, 0.077] | +6.00 [+5.63, +6.42] | +2.34 [+2.17, +2.50] |
| DR-learner | 0.072 [0.067, 0.077] | +5.89 [+5.57, +6.31] | +2.32 [+2.16, +2.50] |

Fit time (s): {'response': 461.1, 's_learner': 672.4, 't_learner': 510.9, 'x_learner': 1360.9, 'dr_learner': 1222.5}.
