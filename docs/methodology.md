# Part B methodology: uplift modelling with held-out evaluation

## What is being estimated

For a user `i`, only one of `Y_i(1)` (outcome if treated) and `Y_i(0)` (outcome if not)
is ever observed, so the user's own effect `Y_i(1) − Y_i(0)` is never seen. Uplift
models estimate the **conditional average treatment effect** of users like `i`:

```
τ(x) = E[Y(1) − Y(0) | X = x]
```

In a randomised experiment, assignment is independent of the potential outcomes, so
`τ(x) = E[Y | X = x, T = 1] − E[Y | X = x, T = 0]`, which can be learned from data.
What matters for targeting is the **ranking** of users by `τ̂(x)`: treat the users at
the top.

## Learners ([`src/uplift/learners.py`](../src/uplift/learners.py))

All use the same gradient-boosted trees (scikit-learn `HistGradientBoosting*`, leaves
of at least 0.1 % of the data, between 100 and 2,000 users, with early stopping on a
slice of the *training* data), so differences come from the strategy.

| Learner | Fit | Score |
|---|---|---|
| Response (baseline) | `P(y \| x)` on treated users only | `P(y \| x, T = 1)` |
| S-learner | one model of `y` on `(x, t)` | `f(x, 1) − f(x, 0)` |
| T-learner | `μ1` on treated, `μ0` on control | `μ1(x) − μ0(x)` |
| X-learner | imputed effects `D1 = y − μ0(x)` (treated), `D0 = μ1(x) − y` (control); regressions `τ1`, `τ0` on them | `e·τ0(x) + (1 − e)·τ1(x)` |
| DR-learner | pseudo-outcome `φ = μ1 − μ0 + t(y − μ1)/e − (1 − t)(y − μ0)/(1 − e)`; regression of `φ` on `x` | that regression |

- The **response model** is what most campaigns use. It ranks users who respond when
  treated, which includes those who would respond anyway.
- The **S-learner**'s trees can ignore `t` when its effect is small, which pulls every
  estimate towards zero.
- The **T-learner**'s two models make separate errors, so their difference is noisy.
- The **X-learner** (Künzel et al., 2019) suits unequal arm sizes.
- The **DR-learner** (Kennedy, 2023) is the per-user version of Part A's AIPW estimator.

`e` is the propensity: in a randomised experiment, the treated share.

In the X- and DR-learners, `μ0` and `μ1` are **cross-fitted** (3 folds). Each user's
imputed effect comes from models that did not see that user, so the second stage does
not learn the first stage's overfitting.

## Evaluation ([`src/uplift/metrics.py`](../src/uplift/metrics.py), [`evaluate.py`](../src/uplift/evaluate.py))

**Held out.** Each dataset is split 70 / 30, stratified by arm and outcome. Models see only
the 70 %; every number reported comes from the 30 %. (The earlier version of this
project scored models on their own training data, which measures fit, not targeting.)

Nobody's own uplift is observed, so a ranking is judged by comparing the treated and
control users who rank above each cut-off. Scores are sorted from highest to lowest.
At every cut-off where the score changes, with `n_t`, `n_c` treated and control users
above it and `r_t`, `r_c` of them responding:

```
uplift curve:  (r_t / n_t − r_c / n_c) · (n_t + n_c)
Qini curve:    r_t − r_c · n_t / n_c                    (Radcliffe, 2007)
```

**AUUC** and the **Qini coefficient** are the area between the model's curve and the
straight line of random targeting, divided by the same area for a perfect ranking. On
that scale 0 is random and 1 is perfect. The perfect Qini ranking puts treated
responders first and control responders last.

**uplift@k** is the treated minus control response rate among the top `k` share of all
users.

These are scikit-uplift's definitions (`uplift_auc_score`, `qini_auc_score`, and
`uplift_at_k` with `strategy="overall"`). The tests check agreement to 1e-12,
including tied scores.

**Observed uplift by tenth.** For each tenth of the ranking: treated rate minus control
rate, with its standard error. A useful ranking shows large uplift at the top and small
or negative uplift at the bottom.

**Intervals.** A Poisson bootstrap gives each test user a weight drawn from Poisson(1)
in every draw, which approximates resampling users but needs no re-sorting. All models
are scored on the same draw, so each model's difference from the response model has its
own interval.

**For whom.** For the best uplift model, the features whose means differ most between
its top and bottom tenth, in standard deviations.

**Arms that differ before treatment.** Part A found Lenta and Criteo's treated and control
users differ on pre-treatment features. As a sensitivity check, a propensity model fitted
on the training users weights each test user by `t/e(x) + (1 − t)/(1 − e(x))`, and every
metric is recomputed with those weights.

## Checking the learners against the truth ([`src/uplift/simulate.py`](../src/uplift/simulate.py))

A simulated experiment with 40,000 users makes each user's true uplift known:
- Baseline response depends on `x0` and `x1`.
- Uplift depends on `x2` (up to +15 points) and is negative when `x3 > 1` (−5 points).

The learners are checked on it before their rankings of real users are trusted: rank
correlation of their scores with the true uplift, and Qini compared with ranking by the
truth.

## What is not claimed

- **No per-user segment labels.** "Persuadable", "sure thing", "lost cause" and
  "sleeping dog" describe a user's two potential outcomes, which are never both
  observed. Labelling users by thresholding noisy estimates gives labels that are mostly
  noise. Instead, the report shows observed uplift by tenth of the ranking, which is
  measured.
- **Uplift is not value.** Targeting the top `k` % only pays if the extra responses are
  worth more than the cost of reaching them. Turning a ranking into a targeting policy
  with costs is Part C.
- **Randomisation is assumed.** Hillstrom passes every design check. For Lenta and Criteo,
  the weighted sensitivity check shows how much the conclusions depend on the
  imbalance Part A found.
