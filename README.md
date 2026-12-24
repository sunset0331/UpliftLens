# UpliftLens: did the campaign work, and for whom?

UpliftLens analyses real randomised marketing experiments in three parts:

| Part | Question | Status |
|---|---|---|
| **A. Experiment analysis** | Did the campaign change behaviour, by how much, and can the experiment be trusted? | **Done** on three real experiments (below) |
| **B. Uplift modelling** | *Which* users does the campaign actually persuade? | **Done** on the same three experiments, judged on held-out users (below) |
| **C. Targeting policy** | What is it worth to target only those users? | **Done**: when targeting pays, against contact costs (below) |

Every number in this README comes from a committed results file in [`outputs/experiment/`](outputs/experiment/), [`outputs/uplift/`](outputs/uplift/) or [`outputs/policy/`](outputs/policy/), produced by code at a recorded commit.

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

## Part B: which users does the campaign persuade?

Average effects hide who responds. An uplift model scores each user by how much the campaign changes their behaviour, `P(visit | treated, x) − P(visit | control, x)`, so the campaign can target the users at the top.

**How the models are judged:**
- **Held out.** Every model is trained on 70 % of an experiment's users and scored on the other 30 %, which it never saw. (The earlier version of this project scored models on their own training data; those results were removed.)
- **Qini.** Measures how well a ranking puts persuadable users first: 0 is random targeting and 1 is perfect.
- **Uplift in the top 10 %.** The treated minus control visit rate among the users each model ranks highest.
- **Intervals.** Brackets are 95 % bootstrap intervals.
- **The bar to beat** is the **response model**: target the users most likely to visit when treated. That is what campaigns usually do, and it includes people who would have visited anyway.

The learners are the S-, T-, X- and DR-learners, all on the same gradient-boosted trees. Definitions are in [`docs/methodology.md`](docs/methodology.md).

| Experiment | Training users | Effect of treating everyone | Best uplift model: Qini, top-10 % uplift | Response model: Qini, top-10 % uplift | Uplift model better? |
|---|---|---|---|---|---|
| Simulated (truth known) | 28,000 | +5.81 pp | S-learner **0.075** [0.056, 0.097], +13.8 pp | 0.031 [0.012, 0.049], +6.5 pp | **Yes**: difference [+0.018, +0.071] |
| Hillstrom, men's e-mail | 29,829 | +7.65 pp | T-learner 0.009 [−0.022, 0.036], +10.2 pp | **0.035** [0.009, 0.060], +13.2 pp | **No**: the response model is better; 3 of 4 learners significantly worse |
| Hillstrom, women's e-mail | 29,885 | +4.51 pp | X-learner **0.054** [0.024, 0.082], +6.9 pp | 0.032 [0.002, 0.058], +9.5 pp | Not significantly: [−0.007, +0.053] |
| Lenta (SMS) | 480,920 | +0.76 pp | T-learner 0.009 [−0.003, 0.021], +2.3 pp | 0.005 [−0.005, 0.015], +0.6 pp | Not significantly: [−0.008, +0.017] |
| Criteo (display ads) | 9,785,714 | +1.03 pp | X-learner **0.091** [0.086, 0.096], +6.4 pp | 0.084 [0.078, 0.089], +5.1 pp | **Yes**: [+0.003, +0.011]; weighted for imbalance, only the S-learner stays clearly ahead |

Full reports, with every model, decile tables and charts: [simulated](outputs/uplift/simulated/report.md), [Hillstrom men's](outputs/uplift/hillstrom_mens/report.md), [Hillstrom women's](outputs/uplift/hillstrom_womens/report.md), [Lenta](outputs/uplift/lenta/report.md), [Criteo](outputs/uplift/criteo/report.md).

**What it shows**

1. **Uplift modelling needs data.**
   - With about 30,000 users and effects of a few points, the learners' extra flexibility mostly fits noise.
   - With ten million users (Criteo), they find the persuadable users better than targeting likely responders does.
   - The truth check rules out a code failure: on the simulated experiment, every learner's ranking correlates 0.64 to 0.81 with the true uplift, against 0.35 for the response model.
2. **Sometimes targeting likely responders is the right call.**
   - On Hillstrom's men's e-mail, the customers most likely to visit also gained most from the e-mail: +13.2 pp in the response model's top tenth, against +7.65 pp on average.
   - A simple response model beat every uplift learner there.
3. **For whom (Hillstrom women's e-mail, the one Hillstrom model that beats random):**
   - The X-learner's top four tenths gain +6.9 to +10.2 pp; tenths six and seven are about zero (−1.0 and −0.6 pp).
   - Its top tenth are customers who already buy women's clothing (100 % against 9 % in the bottom tenth).
   - They are more often new customers (64 % against 10 %), spent more last year (482 against 269) and live in urban areas more often (41 % against 13 %).
4. **A ranking can expose where an experiment is not random.**
   - In Criteo, the X-learner's bottom tenth is 96.9 % treated instead of 85 %, and its few control users visit at 22.7 %.
   - The −18.7 pp there reflects the file's non-uniform sub-sampling (Part A), not ads reducing visits.
   - Every decile table now reports the treated share and flags such slices, and the weighted sensitivity check shows how much Criteo's result depends on the imbalance.

![Criteo Qini curves](outputs/uplift/criteo/charts/qini_curves.png)

What is not claimed:
- **No per-user labels.** Labels such as "persuadable" or "sleeping dog" describe two outcomes per user that are never both observed, so there are none here. Observed uplift by tenth of the ranking is reported instead.
- **No value.** Uplift is not value. Turning a ranking into a targeting policy with costs is Part C, below.

---

## Part C: is targeting worth it, and when?

A contact only pays if the extra visits it causes are worth more than it costs. Costs are not in the data, so they enter as one ratio, **c = cost of one contact ÷ value of one extra visit**, and every result is shown across its whole range. Contacting n customers whose uplift is u earns n × (u − c).

Three policies, judged on the same held-out users as Part B:
- **Contact everyone.**
- **Contact nobody**, which is worth 0.
- **Target by model.** Contact a tenth of a model's ranking only if the model's *predicted* uplift is above c. The rule uses predictions only, never test outcomes, so the decision is made as it would be before a campaign.

The yardstick is **the better of contacting everyone and contacting nobody**. It is chosen with hindsight, which favours the yardstick, not the models. Tenths where treated and control are not balanced (Part B's flag) count for no policy.

| Experiment | Break-even for contacting everyone (average effect) | Gain from targeting at that cost, per 1,000 customers | Targeting beats both blankets (95 %) |
|---|---|---|---|
| Simulated (truth known) | 0.058 | +17 to +26 (all four learners) | all four learners, e.g. S-learner for c from 0.028 to 0.099 |
| Hillstrom, men's e-mail | 0.077 | −5.5 to +2.2, none significant | **never** |
| Hillstrom, women's e-mail | 0.045 | X-learner **+14.0** ± 8.3, S +10.7 ± 7.4, DR +9.8 ± 8.4; T not significant | S, X and DR for c from about 0.033 to 0.060 |
| Lenta (SMS) | 0.0076 | +0.3 to +1.1, none significant | **never** |
| Criteo (display ads) | 0.0103 | **+5.0 to +6.8** (all four, ± 0.4 to 0.7) | all four for c from about 0.001 to **0.059** |

Full reports and charts: [simulated](outputs/policy/simulated/report.md), [Hillstrom men's](outputs/policy/hillstrom_mens/report.md), [Hillstrom women's](outputs/policy/hillstrom_womens/report.md), [Lenta](outputs/policy/lenta/report.md), [Criteo](outputs/policy/criteo/report.md).

**What it shows**

1. **Targeting pays only where the ranking is good.**
   - It pays for Criteo and the women's e-mail, where Part B's models beat random.
   - It never pays for the men's e-mail or Lenta, where they did not.
2. **It matters most near the break-even cost.**
   - Far below it, contact everyone; far above it, contact nobody.
   - The exception is a small group with a much larger effect. Criteo's top tenth gains about 6 points against 1 on average, so targeting it pays until a contact costs almost six times the average effect.
3. **A campaign gets a decision rule, not just a score.** For the women's e-mail:
   - contact everyone while a send costs less than about 3 % of a visit's value;
   - target the top tenths between about 3.3 % and 6 %;
   - send nothing above that.

![Women's e-mail: net value of each policy against the cost of a contact](outputs/policy/hillstrom_womens/policy_value.png)

Limits:
- Decisions come in steps of a tenth of the customers.
- The rule trusts each model's predicted uplift, so a model whose predictions are shrunk towards zero (the S-learner) contacts fewer customers than it should.
- On Criteo, the DR-learner is judged on the 5 of 10 tenths that are balanced, and the X-learner on 8.

---

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                                    # 62 tests, ~20 s

# Part A, Hillstrom: end to end in a minute or two
.venv/bin/python scripts/download_data.py hillstrom
.venv/bin/python scripts/run_experiment_analysis.py --dataset hillstrom --data data/raw/hillstrom.csv.gz

# Part B: the simulated check and both Hillstrom e-mails, ~10 s each
.venv/bin/python scripts/run_uplift.py --dataset simulated
.venv/bin/python scripts/run_uplift.py --dataset hillstrom --data data/raw/hillstrom.csv.gz --arm "Mens E-Mail" --ipw
.venv/bin/python scripts/run_uplift.py --dataset hillstrom --data data/raw/hillstrom.csv.gz --arm "Womens E-Mail" --ipw

# Part C: targeting policy from Part B's results, a second each
for n in simulated hillstrom_mens hillstrom_womens lenta criteo; do .venv/bin/python scripts/run_policy.py --name $n; done

# Lenta and Criteo (3.2 GB CSV): run on 4 CPUs (Kaggle kernels below)
.venv/bin/python scripts/download_data.py lenta
.venv/bin/python scripts/run_experiment_analysis.py --dataset lenta --data data/raw/lenta.csv.gz
.venv/bin/python scripts/run_uplift.py --dataset lenta --data data/raw/lenta.csv.gz --ipw              # ~17 min
.venv/bin/python scripts/run_uplift.py --dataset criteo --data criteo-uplift-v2.1.csv --ipw --bootstrap 300   # ~2 h
```

A new experiment needs a `DatasetSpec` in [`datasets.py`](src/experiment/datasets.py) (group column, designed split, outcomes, features), not new analysis code. Criteo and Lenta ran in Kaggle CPU kernels ([`kaggle/experiment/`](kaggle/experiment/) for Part A, [`kaggle/uplift/`](kaggle/uplift/) for Part B); [`kaggle/package_code.sh`](kaggle/package_code.sh) uploads the committed code with its commit hash, recorded in each dataset's `run.json`.

## Repository layout

```
src/experiment/    Part A: design checks, effects, adjustment, non-compliance, power, report
src/uplift/        Part B and C: data split, learners, metrics, evaluation, simulated check, report, targeting policy
scripts/           command-line runners
kaggle/            Kaggle kernels and code packaging
tests/             pytest suite
outputs/           committed results, reports and charts
docs/              walkthrough of the experiment analysis (Part A) and the uplift methodology (Part B)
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
- Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects (DR-learner). *Electronic Journal of Statistics*.
- scikit-uplift ([github.com/maks-sh/scikit-uplift](https://github.com/maks-sh/scikit-uplift)): the uplift metric definitions used here, and the tests' reference values.

## License

MIT, see [LICENSE](LICENSE).
