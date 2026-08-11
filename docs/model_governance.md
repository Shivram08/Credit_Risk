# Model Governance — Champion/Challenger Card-Loss Proxy Model

**Status:** Finalized (Phase 5). Covers the full modeling lifecycle from data
sourcing through backtesting. Model artifacts referenced below live in
`outputs/metrics/` and `outputs/figures/`; code lives in `spark/` and
`models/`.

---

## 1. Model purpose and scope

**What this is:** a champion/challenger pair of probability-of-default (PD)
models trained on LendingClub unsecured consumer installment loans
(2007–2018 originations), used as a public analog to a credit card loss
book. The exercise is structured to mirror — at small scale — the process a
production credit-risk team would use to challenge a deployed model:
a deliberately simple champion (logistic regression, 3 features) contrasted
against a richer challenger (gradient boosting, 37 features), validated with
an out-of-time vintage split rather than a random holdout, then backtested
across every vintage in the data and stress-tested against a specific
data-quality hypothesis (censoring in recent vintages).

**What it forecasts:** the probability that a loan, based solely on
information knowable **at origination**, is eventually charged off rather
than fully repaid. It is a **borrower/loan-level PD proxy**, not a loss
forecast — there is no loss-given-default (LGD) or exposure-at-default (EAD)
component, so it cannot produce a dollar loss estimate on its own.

**What it explicitly does not do:**
- **No macroeconomic conditioning.** Neither model takes any
  economic/macro variable as input (unemployment rate, HPI, etc.). It
  cannot answer "what happens to losses under a stress scenario" — that is
  a CCAR-style overlay this project does not build (see §7).
- **No calibration guarantee across time.** §4-§6 show both models'
  average predicted probability drifts meaningfully away from the realized
  vintage default rate out-of-sample — the models rank-order risk well
  (AUC 0.68-0.71) but their *level* is not reliable without a vintage-level
  correction they don't have access to at forecast time.
- **Not validated outside this population.** LendingClub unsecured
  personal installment loans, 2007-2018 originations, US borrowers who
  applied for and received an LC loan. Using it as a stand-in for a bank
  credit-card book (as this project's framing does) is an analogy, not a
  validated transfer — underwriting selection effects, revolving vs.
  installment repayment structure, and origination channel all differ.
- **Training window covers one broad credit cycle** (2008-09 recession
  through the 2016-18 expansion) and stops in 2018 — no COVID-era or
  post-2018 data. Performance under a different macro regime is unknown.

---

## 2. Data and known limitations

**Source and scale:** `data/raw/loan.csv`, 2,260,668 rows, 145 columns.
Processed feature table: `data/processed/lendingclub_features/` (parquet,
partitioned by `issue_year`), **1,306,358 rows** after target derivation,
overall default rate **20.09%**.

**Target derivation.** `loan_status` → binary target: `Charged Off`,
`Default`, and `Does not meet the credit policy. Status:Charged Off` → 1;
`Fully Paid` and `Does not meet the credit policy. Status:Fully Paid` → 0;
`Current`, `In Grace Period`, `Late (16-30/31-120 days)` → excluded
(unresolved). The two legacy "does not meet credit policy" statuses were
mapped to their underlying substantive outcome rather than excluded — they
represent 1,988 + 761 = 2,749 rows. Of 2,260,668 raw rows, 954,281 were
excluded as unresolved and a further 29 dropped for null `earliest_cr_line`
(credit history length undefined), leaving 1,306,358.

**Leakage exclusions.** All post-origination fields (`total_pymnt`,
`total_rec_prncp`, `recoveries`, `last_pymnt_d`, `last_credit_pull_d`,
`hardship_*`, `debt_settlement_flag`, `settlement_*`, etc.) are excluded
from every model's feature set — this is a model-risk control, not
incidental cleanup. (These same excluded fields are used *retrospectively*
in §5's censoring analysis, which is a legitimate different use: analyzing
realized outcomes after the fact, not feeding a model.)

**Schema mismatch — FICO is absent from this extract.** `docs/LCDataDictionary.xlsx`
documents `fico_range_low`/`fico_range_high` as origination-time fields;
this raw extract has neither, nor any `last_fico_range_*` field, confirmed
by a full 145-column header dump (not a parsing artifact). **Decision:**
proceed without FICO; use `grade`/`sub_grade` (LendingClub's own
FICO-derived underwriting tiers) as the credit-quality proxy in both models.
This means champion-vs-"a typical FICO-based scorecard" comparisons in this
writeup are really champion-vs-"a grade-based scorecard" — arguably a
*stronger* baseline than raw FICO, since LC's grade already incorporates
more than FICO alone.

**`mort_acc` — vintage-confounded missingness, dropped as a feature.**
100% missing for issue years 2007-2011, ~14% missing for 2012, 0% missing
2013 onward — LendingClub did not collect this field until ~2012-13. Using
it (or its missingness flag) as a model input would let the model partially
learn "which calendar period is this" through a side door, undermining the
entire premise of the out-of-time vintage split. **Dropped entirely** from
both models' feature sets (not for low predictive value — this is a
feature-selection exclusion driven by confounding). Retained in the
processed table for reference.

**Bug found and fixed: `dti_invalid_flag`/`dti_capped_flag` were tri-state.**
Both were originally defined as direct SQL comparisons against `dti_raw`
(`dti_raw < 0`, `dti_raw > 100`). Under SQL three-valued logic, a comparison
against NULL evaluates to NULL, not False — so for the 312 rows with null
`dti`, these "boolean" columns were silently NULL instead of False. Found
when LightGBM's `.astype(int)` failed with a `NoneType` error while building
the challenger. Root cause: two flags built as raw comparisons instead of
via the `F.when()`-with-null-handled-first pattern already used for
`dti_clean`/`dti_bucket`. **Fixed** by wrapping both in
`F.coalesce(..., F.lit(False))` in `spark/feature_pipeline.py` and
regenerating the processed table. Had no effect on row counts or on the
champion (whose 3 features never touch these columns) — would have silently
corrupted them as challenger inputs if unfixed.

**Other data-quality judgment calls** (all flagged, not silently dropped):
`dti` ranges from -1 to 999 (999 looks like a data-entry sentinel) — capped
at 100 (476 rows) and negative values (2 rows) nulled, both flagged.
`mths_since_last_delinq` null verified structural, not missing-at-random
(null-group avg `delinq_2yrs` ≈ 0.007 vs. 0.62 for non-null) — bucketed
(`Never`/`0-12mo`/`12-24mo`/`24-60mo`/`60mo+`) rather than numerically
imputed. `annual_inc` ≤ 0 or null (302 rows) → `loan_to_income` set to null
rather than infinite/zero. `emp_length` "n/a" (75,491 rows, 5.8%) mapped to
null, not 0. `loan_amnt` vs. `funded_amnt`: 99.84% exactly equal (Pearson
0.9995), but 2,061 rows show a real partial-funding gap (max \$21,150 on one
loan; one representative example requested \$22,550 and funded \$12,000) —
`loan_amnt` dropped from the challenger's candidate pool in favor of
`funded_amnt` (what was actually disbursed).

**Censoring severity by vintage — the observed target itself degrades for
recent vintages.** Using the *full* raw population per vintage (not just
the resolved subset the target is built from), the fraction still
unresolved (`Current`/`Late`/`Grace`) as of the dataset's effective snapshot
date (max `last_credit_pull_d` = **2019-03-01**) is ~0% for 2007-2013, 6.0%
for 2014, 11.3% for 2015, **36.8% for 2016, 64.2% for 2017, 90.5% for
2018**. This means the "actual default rate" figures used for 2016-2018
throughout §3-§4 are not final outcomes — see §5 for the full investigation.

---

## 3. Champion vs. challenger performance

Both trained on the same out-of-time split (`outputs/metrics/oot_split.json`):
train on issue_year 2007-2015 (n=825,546, default rate 18.46%), holdout on
2016-2018 (n=480,812, default rate 22.88%).

### Champion — logistic regression, 3 features

`grade`, `dti_bucket`, `revol_util_raw` (unregularized, `revol_util_raw`'s
821 nulls median-imputed at **55.5**, computed on train only). Deliberately
minimal, standing in for "the model deployed in production today."

| Metric | Value |
|---|---|
| AUC | **0.6813** |
| KS | **0.2659** |

Calibration by decile (holdout) — rank-ordering is clean and monotonic, but
every decile under-predicts:

| Decile | Predicted | Actual |
|---|---|---|
| 1 (lowest risk) | 5.1% | 6.6% |
| 5 | 15.6% | 19.8% |
| 10 (highest risk) | 40.1% | 44.9% |

Full 10-decile table: `outputs/metrics/champion_calibration.csv`.

### Challenger — LightGBM, 37 features

Full Phase 1 engineered pool minus `loan_amnt` (§2), `mort_acc`/
`mort_acc_missing` (§2), and any vintage/calendar column — confirmed
programmatically at training time (`challenger.py` asserts no overlap with
`{issue_d, issue_date, issue_year, issue_yq, earliest_cr_line_date}` before
fitting). **LightGBM chosen over XGBoost**: the pool includes
high-cardinality categoricals — `zip3` alone has 945 distinct values,
`addr_state` 51, `sub_grade` 35 — and LightGBM's native categorical
split-finding avoids one-hot-encoding `zip3` into ~945 sparse columns.
Boosting rounds (104) selected via early stopping on the last training
vintage (2015) as an internal validation set, then refit on the full
2007-2015 training window at that fixed round count.

| Metric | Value |
|---|---|
| AUC | **0.7054** |
| KS | **0.2991** |

Top 5 features by gain importance: `sub_grade` (378,857) ≫ `zip3` (159,385)
> `grade` (138,018) > `term_months` (102,645) > `int_rate` (40,539). Notably,
`revol_util_raw` and `dti_bucket` — two of the champion's three features —
do not appear in the top 15 once `dti_clean` (continuous) and richer
grade/geography/term signal are available. Full ranking:
`outputs/metrics/challenger_feature_importance.csv`.

**Interpretation:** the challenger's 12x larger feature set buys a real but
modest lift (+0.024 AUC, +0.033 KS) — grade-family signal still dominates,
but geography (`zip3`) and loan structure (`term_months`, `int_rate`) are
genuine secondary drivers the champion has no way to see. Neither model's
calibration problem (§4) is fixed by the extra features — see below.

---

## 4. Backtest findings — the drift signature across vintages

Scoring both saved models against **every** issue_year (`models/backtest.py`,
full output `outputs/metrics/vintage_backtest.csv`, figure
`outputs/figures/vintage_backtest.png`), not just the 2016-2018 holdout:

- **In-sample (2007-2015, i.e. training years — not a real backtest):** both
  models track realized vintage default rates reasonably well, gaps ranging
  from roughly **-2.9pp to +3.9pp** for the champion (similar for the
  challenger) — the sign flips vintage to vintage with no obvious pattern,
  consistent with ordinary in-sample noise rather than a systematic bias.
- **Out-of-sample (2016-2018, the true backtest):** both models show the
  **same** drift signature —

| Holdout year | Champion gap (actual − predicted) | Challenger gap |
|---|---|---|
| 2016 | +5.5 pp | +5.9 pp |
| 2017 | +4.0 pp | +4.3 pp |
| 2018 | **−2.7 pp** | **−2.8 pp** |

Under-prediction in 2016/2017, flipping to over-prediction in 2018 — and the
gaps are nearly identical in size between the two models despite one having
12x the features and a fundamentally different algorithm. **This is the key
backtest finding: the drift is not a champion-model weakness or an artifact
of a single train/test split — it is a property of the vintages themselves**
that a purely borrower-level model, however rich, cannot see. This directly
motivated the censoring investigation (§5) and the recalibration diagnostic
(§6).

---

## 5. The censoring investigation — both halves of the finding matter

**Question:** is the 2018 over-prediction actually just a label-maturity
artifact — 2018 loans haven't had time to season, so many eventual defaults
are still sitting in `Current` and excluded from the observed rate — making
2018 look artificially safe?

**Method** (`models/censoring_test.py`): used the raw population's
`last_pymnt_d`/`last_credit_pull_d` (excluded from every model's features
per §2, but legitimate here as a retrospective outcome analysis, not a
model input) to (a) measure what fraction of each vintage's *full*
population remains unresolved as of the 2019-03-01 snapshot, and (b) build
an age-matched cumulative default rate — the fraction of each vintage that
had gone bad by a fixed number of months on book, using `last_pymnt_d`
timing as a proxy for when a bad loan actually went bad. Age bands limited
to 6/9/12 months — by 15 months, zero 2018 originations qualify given the
snapshot date.

### Finding 1 (confirms the hypothesis): censoring is real and severe

| Vintage | Still unresolved as of snapshot |
|---|---|
| 2007-2013 | ~0% |
| 2014 | 6.0% |
| 2015 | 11.3% |
| 2016 | **36.8%** |
| 2017 | **64.2%** |
| 2018 | **90.5%** |

The "actual" 2016-2018 default rates used throughout §3-§4 (24.27% /
22.90% / 14.73%) are **not final outcomes** — they are rates among an
early-resolving, non-random subset of each vintage (only 9.5%-63.2% of
2018/2016 has resolved at all) and will continue to shift. This also means
the "under-prediction" the models show for 2016/2017 (§4) is itself measured
against a moving, not-yet-settled target.

### Finding 2 (complicates it): 2018 still looks anomalous even controlling for age

| Vintage | Rate by age 6mo | by 9mo | by 12mo |
|---|---|---|---|
| 2009-2017 historical range | 1.6%-3.7% | 3.1%-6.4% | 4.7%-9.6% |
| 2016 | 2.49% | 4.59% | 6.77% |
| 2017 | 2.44% | 4.26% | 5.99% |
| **2018** | **1.45%** | **2.46%** | **3.32%** |

At every fixed loan age, 2018 is the **lowest of all twelve vintages** in
the dataset — roughly half of 2016's/2017's rate at the same age, below the
entire 2009-2017 historical range. If censoring were the whole story,
age-matching should have erased the gap; it did not.

### Conclusion — stated as both halves, deliberately not collapsed to one

**Censoring/immaturity is real and severe, and it does not fully explain
why 2018 looks different.** A genuine "2018 originations are going bad more
slowly/rarely in their first year" effect survives age-matching. Two
caveats on this conclusion, for the record:
- *Reporting-lag confound:* loans currently `Late (31-120 days)`/`In Grace
  Period` (10,733 loans, 2.2% of 2018's population) haven't yet been
  formally reclassified `Charged Off` and are counted as non-default in the
  age-band metric — this likely understates 2018's true age-12 rate
  somewhat, but nowhere near enough to close a ~2x gap against 2016/2017.
- *Illustrative-only extrapolation:* mature vintages (2013-2015) show their
  age-12 rate runs at ~30% of eventual full-maturity rate (3.3-3.6x
  multiplier). Applying that to 2018's 3.32% suggests an eventual rate
  around **11-12%** — still below 2016/2017, but this is a 3-point
  heuristic, not a survival model.

**Practical implication:** the models' over-prediction on 2018 should not be
read as "the models correctly detected 2018 is safer" (they have no
vintage-awareness to do so) nor dismissed as pure noise from an unfinished
vintage — both the censoring effect and a real performance difference are
present simultaneously. Full detail: `outputs/metrics/censoring_composition.csv`,
`outputs/metrics/censoring_age_curve.csv`, `outputs/figures/censoring_age_curve.png`.

---

## 6. Recalibration diagnostic — proves the drift is base-rate miscalibration, not a deployable fix

**Method** (`models/recalibration.py`): a per-vintage logistic (log-odds
intercept shift) recalibration — `shift = logit(actual_vintage_rate) -
logit(avg_predicted_rate)` — computed separately for 2016, 2017, 2018 using
each vintage's own *realized* default rate, applied to that vintage's
holdout predictions.

| | Champion | Challenger |
|---|---|---|
| AUC before → after | 0.6813 → 0.6865 | 0.7054 → 0.7095 |
| KS before → after | 0.2659 → 0.2713 | 0.2991 → 0.3047 |

Post-recalibration, calibration-by-decile tracks actual default rate closely
in every decile for both models (e.g. challenger decile 10: 50.8% predicted
vs. 48.9% actual, vs. 43.6% vs. 48.1% before). AUC/KS both improve slightly
too — the per-vintage shift also cleans up cross-vintage rank-ordering, not
just within-vintage calibration.

**This confirms the §4 drift is a pure vintage-level base-rate
miscalibration, not a deeper structural flaw in either model** — anchor each
vintage's average prediction to its own realized rate, and the rest of the
model's discrimination carries over cleanly.

**This is explicitly not a deployable method as tested.** It uses each
holdout vintage's own realized outcome as an input to correct that same
vintage's predictions — circular by construction, and per §5, not even
fully known yet for 2016-2018. The diagnostic value is narrower: it shows
that *if* a reliable macro/vintage base-rate forecast existed independently
(§7), overlaying it on either model would likely restore good calibration.
Full detail: `outputs/metrics/recalibration_summary.json`,
`outputs/figures/recalibration_before_after.png`.

---

## 7. What a production version would need differently

- **A real macro overlay, estimated from forecasted conditions, not
  realized outcomes.** §6's recalibration is an oracle — it works because it
  is told the answer. A deployable version needs a macro/vintage base-rate
  adjustment derived from *forecasted* economic conditions (unemployment,
  origination-channel mix, underwriting-standard shifts), i.e. a genuine
  CCAR-style scenario overlay layered on top of the borrower-level PD score
  — a separate modeling problem this project deliberately scoped out (§1).
- **Survival/hazard modeling instead of a fixed binary target.** This
  project's target (`Charged Off` vs. `Fully Paid`, unresolved loans
  excluded) inherently struggles with partially-matured cohorts — it is
  exactly the mechanism behind §5's censoring finding. A production version
  for a still-open book would model time-to-default directly (e.g.
  discrete-time hazard or Cox proportional hazards) so that `Current` loans
  contribute right-censored information instead of being dropped outright.
- **Resolving the open 2018 question needs time or a different technique,
  not more of this project's approach.** With more calendar time, simply
  re-run `models/backtest.py` and `models/censoring_test.py` as 2018 matures
  — the age-curve multiplier in §5 gives a rough sense of when its
  full-maturity rate would stabilize (mature vintages take 60+ months to
  fully resolve). With more modeling effort but no more time, a proper
  hazard model (above) would use the partial information in the
  still-`Current` 2016-2018 loans rather than waiting them out.
- **Schema/data-contract validation before each pipeline run.** §2's FICO
  schema mismatch and dti tri-state bug were both found by accident (a
  header dump done on suspicion; a `.astype(int)` crash). A production
  pipeline needs an automated schema check against the expected data
  dictionary and explicit null-handling tests, not manual discovery.
- **Formal champion/challenger promotion criteria.** This project reports
  challenger metrics alongside the champion's; a production process would
  need a pre-agreed threshold (e.g. minimum AUC/KS lift, calibration
  parity) and sign-off process before a challenger actually replaces a
  champion in production.

---

## 8. Monitoring plan — triggers for re-validation

| Signal | Metric | Trigger |
|---|---|---|
| Population drift | PSI on `grade`, `dti_bucket`, `zip3` distributions per new vintage vs. training population | PSI > 0.1 (moderate) investigate, > 0.25 (major) re-validate |
| Discrimination decay | Rolling AUC/KS on most recent fully-resolved vintage | AUC drops > 0.03 below the 0.6813 (champion) / 0.7054 (challenger) baseline, or below 0.65 absolute |
| Calibration drift | Predicted vs. realized default rate gap by vintage, via `models/backtest.py` re-run each quarter | Gap > 5pp in either direction for two consecutive vintages (matches the magnitude actually observed in §4) |
| **Premature backtesting** (specific to this project's own finding) | Age of vintage being evaluated | Do not treat a vintage's realized default rate as stable ground truth until it has reached the ~24-36 month range implied by §5's maturity-multiplier finding; younger comparisons should use the age-matched method from `models/censoring_test.py`, not raw full-maturity rates |
| Data contract | Automated schema check (column presence/type) against `docs/LCDataDictionary.xlsx` before each pipeline run | Any missing/renamed/retyped column — would have caught §2's FICO gap immediately instead of by manual discovery |
| Macro regime shift | External: national unemployment rate, LC/industry charge-off rate | Qualitative override — re-validate regardless of the statistical triggers above if a material macro shift occurs, since neither model has any macro awareness (§1) |
