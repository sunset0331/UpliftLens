# UpliftLens: did the campaign work, and for whom?

UpliftLens analyses real randomised marketing experiments in three parts:

| Part | Question | Status |
|---|---|---|
| **A. Experiment analysis** | Did the campaign change behaviour, by how much, and can the experiment be trusted? | **Done** on three real experiments (below) |
| **B. Uplift modelling** | *Which* users does the campaign actually persuade? | Being rebuilt with held-out evaluation |
| **C. Targeting policy** | What is it worth to target only those users? | After Part B |

Every number in this README comes from a committed results file in [`outputs/experiment/`](outputs/experiment/), produced by code at a recorded commit.

---

## Data: three real randomised experiments

| Dataset | Units | Groups | Outcomes | Source |
|---|---|---|---|---|
| **Criteo Uplift v2.1** | 13,979,592 users | ads vs no ads (85 / 15) | visit, conversion, exposure | [Criteo AI Lab](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) |
| **Hillstrom (MineThatData)** | 64,000 customers | men's e-mail / women's e-mail / none (⅓ each) | visit, conversion, spend | [Kevin Hillstrom, 2008](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) |
| **Lenta** | 687,029 customers | SMS vs none (75 / 25) | store visit | BigTarget hackathon (Lenta & Microsoft, 2020), [scikit-uplift release](https://github.com/maks-sh/scikit-uplift-data) |

Hillstrom and Lenta are downloaded by [`scripts/download_data.py`](scripts/download_data.py), which rejects any file whose MD5 differs from the hash scikit-uplift publishes.

Two privacy changes made by Criteo matter for the analysis, both stated on its dataset card: the 12 features `f0`–`f11` are **randomly projected** (no readable meaning), and the file was **sub-sampled non-uniformly** "so that the original incrementality level cannot be deduced". Criteo effect sizes here are therefore **not its real campaign effect**.

---

## Part A in one table: the same pipeline on a clean and two imbalanced experiments

| | **Hillstrom** | **Criteo** | **Lenta** |
|---|---|---|---|
| Sample ratio | ✅ passes (p = 0.9) | ✅ vs the file's 85 %, ❌ vs the documented 84.6 % | ✅ passes (p = 0.08) |
| Covariate balance | ✅ 0 of 9 beyond 4 SE | ❌ 12 of 12 | ❌ 96 of 276 |
| Propensity AUC (0.5 = random) | ✅ 0.50 | ❌ 0.511 | ❌ 0.512 (0.560 with the two campaign-history features) |
| Primary effect, unadjusted | men's e-mail, visit **+7.66 pp** (+72 %) | ads, visit **+1.03 pp** (+27 %) | SMS, store visit **+0.75 pp** (+7.4 %) |
| Primary effect, adjusted (3 estimators) | +7.58 to +7.62 pp | **+0.64 to +0.75 pp** | **+0.58 to +0.60 pp** |
| Effect of adjustment | none (< 0.1 pp) | about −⅓ | about −⅕ |

The clean experiment shows the pipeline leaves a good experiment alone: every check passes and four estimators agree within 0.1 pp. Where the checks fail, adjustment moves the answer, and the size of the move is reported rather than hidden.

---

## Part A on Criteo: when the checks fail (13,979,592 rows)

Full report: [`outputs/experiment/criteo/report.md`](outputs/experiment/criteo/report.md) · raw numbers: [`results.json`](outputs/experiment/criteo/results.json)

### 1. Can the experiment be trusted? The design checks catch the sub-sampling

| Check | Result |
|---|---|
| Sample ratio vs the file's 85 / 15 split | exact match (85.0000 %) |
| Sample ratio vs the 84.6 % the dataset card states | **mismatch** (chi² = 1,717) |
| Covariate balance, all users | **all 12 features imbalanced beyond 4 SE** (max standardised difference 0.049, f3; under randomisation ~0.0007 is expected) |
| Balance among non-visitors | imbalance halves (max 0.024) but remains |
| Propensity model ROC AUC | 0.511 (0.5 under randomisation) |
| Duplicate rows | 9.0 %, all among non-visitors (0.00 % of visitors) |

In a clean experiment, treated and control users look alike before treatment. Here they do not, which is what the documented non-uniform sub-sampling would produce. The imbalance shrinks but does not vanish among non-visitors, so the sampling was not purely outcome-based.

<img src="outputs/experiment/criteo/charts/covariate_balance.png" width="70%">

### 2. How big is the effect? Adjustment removes about a third of the raw lift

| Estimator | Visit effect | Relative lift | Conversion effect | Relative lift |
|---|---|---|---|---|
| Unadjusted difference | +1.034 pp | +27.1 % | +0.115 pp | +59.4 % |
| Regression adjustment (ANCOVA) | +0.698 pp | +18.3 % | +0.092 pp | +47.3 % |
| CUPAC (cross-fitted ML covariate) | +0.635 pp | +16.6 % | +0.090 pp | +46.2 % |
| Doubly robust (AIPW) | +0.747 pp | +19.6 % | +0.100 pp | +51.6 % |

Control rates: visit 3.820 %, conversion 0.194 %. All intervals are in the report; every estimate is far from zero.

- **The raw difference overstates the effect.** The features that differ between groups also predict visiting, so part of the raw +1.03 pp is the imbalance, not the ads. Three independent adjustments put the visit lift at **+0.64 to +0.75 pp (+17 % to +20 %)**.
- **At 14 M users the adjusted estimates disagree with each other by more than their own intervals** (CUPAC [0.61, 0.66] vs AIPW [0.72, 0.77]). The defensible statement is the range across methods, not any single interval: model choice matters once sampling noise is this small.
- Adjustment also narrows the intervals (standard error 0.83–0.87× the unadjusted one for visit).

<img src="outputs/experiment/criteo/charts/effects_forest.png" width="85%">

### 3. Being assigned vs actually seeing an ad

Only **3.6 %** of treated users were actually exposed (control users never were). The effect of *assignment* (ITT, above) is therefore diluted; the effect of *exposure* on the users that assignment gets exposed is estimated with the Wald / instrumental-variable estimator (LATE = ITT ÷ exposure rate):

| Visit | Estimate |
|---|---|
| Effect of assignment (ITT) | +1.03 pp |
| Effect of exposure (LATE, Wald) | **+28.7 pp** [27.9, 29.5] |
| Effect of exposure (LATE, covariate-adjusted AIPW) | **+21.2 pp** [20.5, 21.9] |
| Naive: exposed vs control | +37.6 pp (selection-biased) |

Comparing exposed users with everyone else overstates the effect by about 9–16 pp: the users ads reach were already more likely to visit. The IV estimate removes that selection.

<img src="outputs/experiment/criteo/charts/assignment_vs_exposure.png" width="85%">

### 4. Power

At this size the test can detect a **1.1 %** relative change in visits and **4.8 %** in conversions (80 % power, α = 0.05). A follow-up test of a +2 % conversion lift would need about **79 million** users at the same 85/15 split; see the [power curve](outputs/experiment/criteo/charts/power_curve.png).

### 5. Hillstrom: three groups, spend, and multiple comparisons

[Report](outputs/experiment/hillstrom/report.md)

| vs no e-mail | Visit | Conversion | Spend per customer |
|---|---|---|---|
| Men's e-mail | +7.66 pp (+72 %) | +0.68 pp (+119 %) | +$0.77 (+118 %) |
| Women's e-mail | +4.52 pp (+43 %) | +0.31 pp (+54 %) | +$0.42 (+65 %) |

Two e-mails × three outcomes is six tests, so p-values are **Holm-corrected** across the family; all six remain significant (largest adjusted p = 0.0011). Spend is zero for 99 % of customers with a few large purchases, so its effect is a difference in means with Welch errors and a delta-method interval on the ratio; a simulation test checks its coverage on data of that shape.

<img src="outputs/experiment/hillstrom/charts/effects_forest.png" width="90%">

### 6. Lenta: when a "pre-treatment" feature isn't safe to adjust for

[Report](outputs/experiment/lenta/report.md)

Lenta's worst-balanced features are `response_sms` and `response_viber`, customers' response rates to *previous* campaigns (SMD +0.20 and +0.07; test customers have fewer zero-response histories). They were recorded before this campaign, but they can be changed by *earlier* campaign assignment, for example if control is a long-running holdout. Adjusting for a variable that assignment can change is a **bad control**: it can remove part of the effect. The pipeline therefore keeps them in the balance check, leaves them out of the adjustment, and reports a sensitivity estimate that includes them (+0.64 pp, against +0.58 to +0.60 pp without). The cause is not documented, so the README reports the imbalance without claiming why it exists.

<img src="outputs/experiment/lenta/charts/covariate_balance.png" width="65%">

### Methods

| Step | Method | Code |
|---|---|---|
| Dataset specs | columns, design shares, outcome types, features left out of adjustment | [`datasets.py`](src/experiment/datasets.py) |
| Sample ratio | χ² goodness of fit against the designed split, any number of groups | [`srm.py`](src/experiment/srm.py) |
| Balance | standardised mean differences with z-scores; cross-fitted propensity AUC; balance within outcome strata | [`balance.py`](src/experiment/balance.py) |
| Effects | difference in proportions or means, Wald / Welch / delta-method intervals | [`effects.py`](src/experiment/effects.py) |
| Multiple comparisons | Holm step-down correction | [`multiple.py`](src/experiment/multiple.py) |
| Adjustment | ANCOVA with HC1 robust errors (tolerates collinear features); CUPAC; AIPW with 3-fold cross-fitted gradient boosting | [`adjustment.py`](src/experiment/adjustment.py) |
| Non-compliance | Wald / IV estimate with delta-method and influence-function errors | [`noncompliance.py`](src/experiment/noncompliance.py) |
| Power | minimum detectable effect and sample size, unequal allocation | [`power.py`](src/experiment/power.py) |

Every estimator is tested on simulated data with a known true effect (interval coverage, bias removal under imbalance, IV recovery under selection): [`tests/`](tests/). A plain-language walkthrough of each method is in [`docs/experiment_analysis.md`](docs/experiment_analysis.md).

---

## Part B: uplift modelling (being rebuilt)

Average effects hide who responds. Uplift modelling estimates each user's effect:

```
uplift(x) = P(visit | treated, x) − P(visit | control, x)
```

| Segment | Effect of treatment | Action |
|---|---|---|
| **Persuadables** | act only if treated | target |
| **Sure Things** | act regardless | wasted budget |
| **Lost Causes** | never act | skip |
| **Sleeping Dogs** | act *less* if treated | avoid |

The T-learner, X-learner ([Künzel et al., 2019](https://arxiv.org/abs/1706.03461)) and uplift tree in [`src/models/`](src/models/) and the Qini / AUUC metrics in [`src/evaluation/`](src/evaluation/) are being rebuilt: the earlier results were computed on the same data the models were trained on, so they have been removed rather than reported. The rebuild evaluates on a held-out split with confidence intervals.

---

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install numpy pandas scipy scikit-learn pyarrow matplotlib pytest
.venv/bin/python -m pytest                                    # 41 tests, ~15 s

# Hillstrom, end to end in a minute or two
.venv/bin/python scripts/download_data.py hillstrom
.venv/bin/python scripts/run_experiment_analysis.py --dataset hillstrom --data data/raw/hillstrom.csv.gz

# Lenta (~20 min on 4 CPUs) and Criteo (3.2 GB CSV, ~1 h on 4 CPUs)
.venv/bin/python scripts/download_data.py lenta
.venv/bin/python scripts/run_experiment_analysis.py --dataset lenta --data data/raw/lenta.csv.gz
.venv/bin/python scripts/run_experiment_analysis.py --dataset criteo --data criteo-uplift-v2.1.csv
```

A new experiment needs a `DatasetSpec` in [`datasets.py`](src/experiment/datasets.py) (group column, designed split, outcomes, features), not new analysis code. Criteo and Lenta ran in a Kaggle CPU kernel ([`kaggle/experiment/`](kaggle/experiment/)); [`kaggle/package_code.sh`](kaggle/package_code.sh) uploads the committed code with its commit hash, recorded in each dataset's `run.json`.

## Repository layout

```
src/experiment/    Part A: design checks, effects, adjustment, non-compliance, power, report
src/models/        Part B: T-learner, X-learner, uplift tree, segmentation (being rebuilt)
src/evaluation/    Part B/C: Qini, AUUC, campaign simulation (being rebuilt)
src/etl/           data loading
scripts/           command-line runners
kaggle/            Kaggle kernels and code packaging
tests/             pytest suite
outputs/           committed results, reports and charts
docs/              methodology and a walkthrough of the experiment analysis
dashboards/        Streamlit dashboard (Part B)
```

## References

- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift Modeling.* Criteo AI Lab.
- Deng, A., Xu, Y., Kohavi, R., Walker, T. (2013). *Improving the sensitivity of online controlled experiments by utilizing pre-experiment data* (CUPED). WSDM.
- DoorDash Engineering (2020). *Improving experimental power through Control Using Predictions as Covariates* (CUPAC).
- Robins, J., Rotnitzky, A., Zhao, L. (1994). Estimation of regression coefficients when some regressors are not always observed (AIPW). *JASA*.
- Chernozhukov, V., et al. (2018). Double/debiased machine learning for treatment and structural parameters (cross-fitting). *Econometrics Journal*.
- Angrist, J., Imbens, G., Rubin, D. (1996). Identification of causal effects using instrumental variables (LATE). *JASA*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.
- Fabijan, A., et al. (2019). Diagnosing sample ratio mismatch in online controlled experiments. *KDD*.
- Künzel, S., et al. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*.
- Radcliffe, N. (2007). Using control groups to target on predicted lift. *DMA Analytics*.

## License

MIT, see [LICENSE](LICENSE).
