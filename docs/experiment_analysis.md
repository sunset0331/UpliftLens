# Experiment analysis: a walkthrough

What each step of Part A does, why it is there, and what it found on the Criteo
data. Numbers come from [`outputs/experiment/criteo/results.json`](../outputs/experiment/criteo/results.json).

## The setup

An A/B test splits users at random: **treatment** (shown ads) and **control**
(held out). Randomisation is what makes the comparison causal. Because a coin
decided who got ads, the two groups are alike in everything except the ads, so
any difference in outcomes is caused by the ads.

Every step below either checks that this assumption holds, or measures the
effect as precisely and honestly as the data allows.

---

## 1. Sample ratio mismatch (SRM): did the split happen as designed?

**Idea.** If users were assigned 85/15, the observed split should be very close to 85/15. A
χ² test compares observed counts with expected ones. A tiny p-value means
something broke: logging lost users from one arm, a bot filter hit one arm
harder, and so on. Industry practice is to **stop and debug before reading any
result** when p < 0.001.

**Criteo.** The file is split at exactly 85.0000 %, so no mismatch against 85 %.
The dataset card says 84.6 %, though, and against that the test fails badly
(χ² = 1,717). The published file was built to a fixed 85 % after sampling, so
**SRM cannot validate the original randomisation here**. The next check can.

---

## 2. Covariate balance: do the groups look alike before treatment?

**Idea.** The features (`f0`–`f11`) were recorded *before* the ads, so
randomisation should make their averages equal in both groups. The
**standardised mean difference (SMD)** is the gap in averages divided by the
spread. With 14 M users, chance alone gives SMDs of about 0.0007, so z = SMD /
0.0007 says whether a gap is chance or systematic.

A second check trains a model to **predict which group a user is in** from the
features (cross-fitted, so it is scored only on users it did not train on). Under
randomisation it can't do better than a coin flip, so its ROC AUC should be 0.5.

**Criteo.** All 12 features are imbalanced beyond 4 SE (largest SMD 0.049,
about 65 standard errors), and the model reaches AUC 0.511. The groups are not
alike. The dataset card explains why: the file was *"sub-sampled non-uniformly"*
for privacy.

**Balance within outcome strata.** If the sampling depended only on the outcome
(e.g. dropping more non-visitors from one arm), non-visitors would still be
balanced. They are not: imbalance halves (max SMD 0.024) but remains. So the
sampling also depended on something else. The *visitor* stratum is imbalanced in
any experiment, because treatment changes *who* becomes a visitor, so it is not a
fair test on its own.

> **Interview line.** "The randomisation checks failed. I traced it to documented
> privacy sub-sampling, and that changed how I estimated the effect."

---

## 3. The effect: difference in proportions

**Idea.** Visit rate in treatment minus visit rate in control:
4.854 % − 3.820 % = **+1.034 percentage points**, or +27.1 % relative.

- **Confidence interval.** The standard error of a difference in proportions is
  √(p₁(1−p₁)/n₁ + p₀(1−p₀)/n₀), and the 95 % interval is ±1.96 × SE.
- **Relative lift.** p₁/p₀ − 1, with an interval from the *delta method* on
  log(p₁/p₀).
- A simulation test checks these intervals cover the truth 95 % of the time.

With imbalanced groups this raw number mixes the ad effect with the feature
differences, which is why the next step exists.

---

## 4. Covariate adjustment: ANCOVA (CUPED), CUPAC, AIPW

Adjusting for pre-treatment features does two jobs:

1. **Precision.** Features explain part of the outcome's variance; removing it narrows
   the interval. This is **CUPED**, which Microsoft, Netflix and Booking use to
   make tests faster.
2. **Bias correction.** When groups differ on features that predict the outcome,
   adjustment removes the part of the raw gap those features explain.

| Method | How it adjusts | Criteo visit effect |
|---|---|---|
| **ANCOVA** | Linear regression of outcome on treatment + features; the treatment coefficient is the effect. This is CUPED in a form that stays valid when groups are imbalanced. Robust (HC1) errors. | +0.698 pp |
| **CUPAC** | Same, but the single covariate is a machine-learned prediction of the outcome from the features. Captures non-linear signal. | +0.635 pp |
| **AIPW (doubly robust)** | Combines an outcome model and a propensity model; correct if *either* model is right. | +0.747 pp |

**Cross-fitting.** Every ML prediction comes from a model trained on *other*
users (3 folds). Without it, models can overfit each user's own outcome and bias
the result.

**What Criteo showed.** All three adjusted estimates land at +0.64 to +0.75 pp,
about **a third below the raw +1.03 pp**, so the imbalance was inflating the raw
lift. At 14 M users, though, the three methods disagree with each other by more
than their intervals. That tells you how much the answer depends on the
adjustment model, and the honest report is the **range across methods**.

---

## 5. Non-compliance: assigned vs actually exposed

**Idea.** Being *assigned* to the ad group is random. *Seeing* an ad is not:
only 3.6 % of treated users were exposed, and exposed users differ from the rest.

- **ITT** (intention to treat) = the effect of assignment = +1.03 pp. This is
  what the *campaign* achieved.
- **LATE** = ITT ÷ (share exposed) = 1.034 / 0.036 = **+28.7 pp**. This is the
  effect of *seeing an ad* on the users assignment gets exposed.
  - It works because assignment is random and only affects visits *through*
    exposure.
  - Random assignment is used as an **instrument** for exposure (Angrist, Imbens
    & Rubin, 1996).
  - With covariate adjustment (AIPW) it is +21.2 pp.
- **The naive comparison**, exposed users vs control, says **+37.6 pp**: too
  high by 9–16 pp, because ads reach users who were already more likely to visit.
  That gap is **selection bias**, measured.

> **Interview line.** "Comparing people who saw the ad with people who didn't is
> confounded. I used random assignment as an instrument to get the causal effect
> of exposure."

---

## 6. Power: what could this test detect?

**Idea.** The **minimum detectable effect (MDE)** is the smallest true effect
the test would catch 80 % of the time at α = 0.05:

MDE = (z₀.₉₇₅ + z₀.₈) × SE

**Criteo.**
- At 14 M users, the MDE is **1.1 %** relative for visits and **4.8 %** for
  conversions.
- Conversions are rare (0.19 %), so detecting a +2 % conversion lift would need
  about **79 million users**.
- This is why companies often test on a frequent proxy metric (visits) rather
  than a rare one (purchases).

---

## What to remember

1. Check the experiment before reading results: sample ratio, then covariate balance.
2. When balance fails, find out *why* before choosing an estimator.
3. Adjust for pre-treatment covariates to gain precision, and to correct bias when groups differ.
4. Separate the effect of *assignment* (what the campaign achieved) from the effect of *exposure* (what seeing the ad does).
5. With huge samples, sampling error vanishes and **model choice** becomes the main uncertainty. Report the range across methods.

---

## Three more lessons from Hillstrom and Lenta

### A clean experiment looks different (Hillstrom)

Hillstrom's 64,000 customers were randomly split three ways. Every check passes:
no feature beyond 4 SE, a propensity model at AUC 0.50, and all four estimators
within 0.1 pp of each other. **Adjustment does nothing here, and that is the
expected result:** with balanced groups there is no bias to remove. Seeing this
next to Criteo is what makes the Criteo finding convincing.

One caution it teaches: among *visitors only*, even this clean experiment looks
imbalanced (SMD up to 0.21). The e-mail changes *who* visits, so comparing
visitors across groups compares different people. Conditioning on an outcome
the treatment affects is called **collider bias**.

### Several tests at once: the Holm correction (Hillstrom)

Two e-mails × three outcomes = six tests. Each test at α = 0.05 has a 5 % false
alarm rate, so six tests together have up to about a 26 % chance of at least one.
**Holm** sorts the p-values and multiplies the smallest by 6, the next by 5, and
so on (keeping them increasing), which controls the chance of *any* false
positive. It is always at least as powerful as Bonferroni (multiply all by 6).

**Spend** needs its own treatment: 99 % of customers spend nothing and a few spend
hundreds. The average is still a fair target with 21,000 customers per group, with
a standard error that allows the groups different variances (Welch).

### A bad control (Lenta)

Not every "before the campaign" variable is safe to adjust for. Lenta's
`response_sms` is how often a customer responded to *previous* SMS campaigns. If
the control group was also kept out of earlier campaigns, assignment itself
changed this variable, and adjusting for it would subtract part of the effect
being measured. The rule used here: **variables that earlier assignment could
have changed stay in the balance check and out of the adjustment**, with a
sensitivity estimate that shows how much they matter (+0.64 pp with them,
+0.60 pp without, for the regression-adjusted estimate).

> **Interview line.** "I left two historical features out of the adjustment
> because they could themselves be outcomes of earlier treatment, and I reported
> how the estimate changes if you include them."
