# Uplift: simulated, treatment vs control, outcome y

Trained on 28,000 users, judged on 12,000 held-out users (51 % treated), 6 features. Brackets are 1000-draw Poisson-bootstrap 95 % intervals.

Treating everyone in the test set: 27.90% vs 22.09%, an uplift of **+5.81 pp** [+4.26, +7.35].

## How well each model ranks users by uplift

AUUC and Qini: 0 is random targeting, 1 a perfect ranking. Uplift@k: treated minus control response rate among the top k % of users by the model's score, in percentage points.

| Model | AUUC | Qini | uplift@10 % | uplift@20 % | uplift@30 % | Qini − response model |
|---|---|---|---|---|---|---|
| Response model (baseline) | 0.027 [0.010, 0.042] | 0.031 [0.012, 0.049] | +6.46 [+0.68, +12.14] | +9.21 [+5.21, +13.07] | +7.76 [+4.55, +10.89] | – |
| S-learner | 0.060 [0.044, 0.077] | 0.075 [0.056, 0.097] | +13.79 [+9.21, +18.41] | +13.28 [+10.42, +16.89] | +13.56 [+11.04, +16.61] | [+0.018, +0.071] |
| T-learner | 0.046 [0.029, 0.063] | 0.056 [0.036, 0.078] | +14.08 [+8.88, +19.34] | +11.31 [+7.63, +14.88] | +11.53 [+8.77, +14.68] | [+0.003, +0.048] |
| X-learner | 0.050 [0.034, 0.068] | 0.062 [0.042, 0.085] | +13.26 [+8.32, +17.97] | +12.42 [+9.04, +15.91] | +10.80 [+8.07, +13.76] | [+0.006, +0.056] |
| DR-learner | 0.046 [0.031, 0.063] | 0.057 [0.039, 0.078] | +9.77 [+4.58, +14.90] | +12.69 [+8.97, +16.51] | +10.53 [+7.72, +13.62] | [+0.003, +0.051] |

Simulated data, so the truth is known: ranking by the true uplift scores Qini 0.072. Rank correlation of each model's scores with the true uplift: Response model (baseline) +0.35, S-learner +0.79, T-learner +0.64, X-learner +0.81, DR-learner +0.74.

## Observed uplift by tenth of the ranking (S-learner, the best uplift model by Qini)

Treated share is a check on each tenth: in a randomised slice it stays near the test set's 51%. A tenth far from it compares users who differ before treatment, so its uplift is not an effect of the campaign. Marked ⚠: more than 5 points and more than 4 standard errors away.

| Tenth | Users | Treated share | Mean predicted uplift | Treated rate | Control rate | Observed uplift (pp) |
|---|---|---|---|---|---|---|
| 1 | 1,200 | 51.6% | +13.65 | 28.59% | 14.80% | +13.79 ± 4.58 |
| 2 | 1,200 | 52.2% | +10.28 | 31.74% | 19.02% | +12.72 ± 4.86 |
| 3 | 1,200 | 48.2% | +8.37 | 34.60% | 20.10% | +14.51 ± 5.00 |
| 4 | 1,200 | 51.8% | +6.59 | 29.74% | 20.93% | +8.81 ± 4.89 |
| 5 | 1,200 | 50.4% | +4.82 | 28.76% | 25.04% | +3.72 ± 5.01 |
| 6 | 1,200 | 53.3% | +3.15 | 26.56% | 21.96% | +4.60 ± 4.84 |
| 7 | 1,200 | 50.7% | +1.71 | 26.44% | 22.67% | +3.76 ± 4.86 |
| 8 | 1,200 | 47.8% | +0.58 | 25.26% | 27.64% | -2.37 ± 4.99 |
| 9 | 1,200 | 50.6% | -0.41 | 22.90% | 22.60% | +0.30 ± 4.74 |
| 10 | 1,200 | 49.0% | -1.88 | 24.32% | 25.49% | -1.17 ± 4.89 |

## For whom: top vs bottom tenth of the S-learner ranking

| Feature | Top 10 % mean | Bottom 10 % mean | All users | Standardised difference |
|---|---|---|---|---|
| x2 | 0.904 | -1.08 | -0.0149 | +1.96 |
| x3 | -0.472 | 0.34 | 0.00647 | -0.81 |
| x0 | -0.54 | 0.0236 | 0.0101 | -0.56 |
| x4 | -0.0587 | 0.336 | 0.00157 | -0.39 |
| x5 | -0.127 | 0.0165 | -0.000832 | -0.14 |
| x1 | 0.0928 | 0.187 | 0.00169 | -0.09 |

Fit time (s): {'response': 0.3, 's_learner': 0.2, 't_learner': 0.3, 'x_learner': 1.1, 'dr_learner': 1.0}.
