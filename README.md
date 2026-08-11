# Champion/Challenger Credit Loss Forecasting

A champion/challenger credit-risk case study on 1.3M+ LendingClub loans (2007–2018), built to mirror — at small scale — how a production credit-risk team challenges a deployed model: a deliberately simple champion, a richer challenger, an out-of-time vintage backtest, and a specific data-quality hypothesis chased down to a real (and only partially satisfying) answer.

**[Open `dashboard.html`](dashboard.html) in your browser for an interactive version of every chart below** (no install, no server — just double-click it).

For full methodology, every judgment call, and the complete numbers, see [`docs/model_governance.md`](docs/model_governance.md) — this README is the 5-minute version.

## Summary

This project trains and backtests two PD (probability-of-default) models on LendingClub's public loan data as a stand-in for a credit-card loss book, using PySpark for feature engineering and an out-of-time vintage split rather than a random holdout — the same structural discipline CCAR/allowance loss-forecasting work requires. The interesting result isn't "the fancier model won" (it did, modestly). It's that both models drift out-of-sample in **nearly identical ways**, which turned into a genuine investigation of *why* — one with a real, nuanced answer rather than a tidy one.

## Data

Source: LendingClub accepted-loan data, 2,260,668 raw rows. Features are restricted to what's knowable **at origination** — loan terms, borrower financials, and a credit-bureau snapshot — with every post-origination field (payment history, recoveries, hardship/settlement flags) explicitly excluded to prevent leakage.

One finding shaped the whole feature set: **the data dictionary documents FICO fields that don't exist in this extract.** A full 145-column header dump confirmed `fico_range_low`/`fico_range_high` are simply absent — not a parsing bug, a genuine schema mismatch between the dictionary and this data pull. `grade`/`sub_grade` (LendingClub's own FICO-derived underwriting tiers) stand in as the credit-quality signal instead. Full detail, plus a second finding (a null-handling bug caught mid-Phase-3 and fixed at the source), in `docs/model_governance.md` §2.

Final modeling table: **1,306,358 loans**, 20.09% overall default rate, after excluding unresolved loans (`Current`, `Late`, `In Grace Period`) from the binary target.

## Approach: champion vs. challenger

- **Champion** — logistic regression, 3 features (`grade`, `dti_bucket`, `revol_util_raw`). Deliberately minimal — this stands in for "the model already in production."
- **Challenger** — LightGBM, 37 features (the full engineered pool, minus a couple of features dropped for vintage-confounded missingness — see governance doc §2). LightGBM was chosen specifically because the feature set includes high-cardinality categoricals (`zip3` has 945 distinct values) that would otherwise need to be one-hot encoded.
- Both trained on the **same out-of-time split**: issue years 2007–2015 for training, 2016–2018 held out — never a random shuffle.

<img src="outputs/figures/calibration_by_model.png" alt="Calibration by decile, champion vs challenger" width="700">

Both models rank-order risk cleanly (calibration is monotonic across every decile) but **both under-predict at every decile** on the holdout — the first hint that something vintage-level, not model-level, is going on.

<img src="outputs/figures/feature_importance_top15.png" alt="Challenger feature importance, top 15" width="620">

The challenger's richer feature set doesn't just re-derive the champion's story: `sub_grade` and `grade` still dominate, but `zip3` (geography) ranks #2 overall, and `term_months`/`int_rate` beat out `revol_util_raw` and `dti_bucket` — two of the champion's own three features don't make the top 15.

## Results

| Metric | Champion | Challenger |
|---|---|---|
| AUC | 0.6813 | **0.7054** |
| KS | 0.2659 | **0.2991** |

**[Open `dashboard.html`](dashboard.html) for the interactive version of this chart** — hover any point, toggle either model off.

<img src="outputs/figures/vintage_drift_curve.png" alt="Predicted vs actual default rate by vintage" width="760">

The headline result: scoring both models against **every** vintage (not just the holdout) shows both track training-era vintages well, then drift almost identically out-of-sample — under-predicting 2016 (+5.5pp champion / +5.9pp challenger) and 2017 (+4.0pp / +4.3pp), then flipping to over-predicting 2018 (−2.7pp / −2.8pp). **A 12x larger, algorithmically different model showed the same drift, in the same direction, by nearly the same amount** — strong evidence this is a property of the vintages, not a weakness in either model.

## The censoring investigation

This is the finding that took the most digging, and it doesn't resolve into a clean one-liner — deliberately.

**Hypothesis:** the 2018 over-prediction is a label-maturity artifact — 2018 loans haven't had time to season, so many eventual defaults are still sitting in `Current` status and excluded from the observed rate, making 2018 look artificially safe.

<img src="outputs/figures/age_matched_curves.png" alt="Age-matched default rate by vintage" width="700">

**Both halves of the answer turned out to matter:**

1. **Censoring is real and severe.** Using the *full* raw population (not just the resolved loans the target is built from), **90.5% of 2018 originations, 64.2% of 2017, and 36.8% of 2016** are still unresolved as of the dataset's effective snapshot date (March 2019). The "actual" default rates used everywhere above for 2016–2018 are not final numbers.
2. **But it doesn't fully explain 2018.** Comparing every vintage at the *same loan age* (6/9/12 months on book, controlling for maturity directly) still shows 2018 as the **lowest of all twelve vintages** — roughly half of 2016's/2017's rate at the same age. If censoring were the whole story, age-matching should have erased the gap. It didn't.

So: a real "2018 originations are going bad more slowly in their first year" effect survives even after correcting for the censoring, which is itself severe and worth flagging on its own. Neither half cancels the other. Full numbers, plus two caveats on the age-matched method, in `docs/model_governance.md` §5.

## Recalibration diagnostic

<img src="outputs/figures/recalibration_comparison.png" alt="Recalibration before and after, champion and challenger" width="760">

A per-vintage log-odds shift — using each holdout vintage's **own realized default rate** — closes the calibration gap cleanly for both models (and even nudges AUC/KS up slightly). This confirms the drift above is pure vintage-level base-rate miscalibration, not a deeper flaw in either model's discrimination.

**This is a diagnostic, not something deployable as built.** It uses the answer (each vintage's realized rate) as an input to correct that same vintage's predictions — circular by construction, and per the censoring finding above, not even fully known yet for 2016–2018. Its value is narrower: it shows that *if* a genuine macro/vintage base-rate forecast existed independently, layering it on either model would likely restore good calibration. That forecast is a separate modeling problem this project didn't build — see below.

## What I'd do with more time

- **A real macro overlay** estimated from *forecasted* conditions (unemployment, underwriting-mix shifts) rather than realized outcomes — the genuine, deployable version of the recalibration diagnostic above.
- **Survival/hazard modeling** instead of a fixed binary target, so still-`Current` loans contribute right-censored information instead of being excluded outright — this is the structurally correct fix for the censoring problem, not just a workaround.
- **Revisit 2018 as more data resolves.** The age-matched curves give a rough sense of when its eventual rate would stabilize; a mature-vintage multiplier suggests something in the 11-12% range, but that's a 3-point heuristic, not a forecast.

## Repo structure

```
credit_risk/
├── spark/feature_pipeline.py       # Phase 1 — raw CSV → cleaned parquet
├── models/
│   ├── champion.py                 # Phase 2 — logistic regression
│   ├── challenger.py               # Phase 3 — LightGBM
│   ├── backtest.py                 # Phase 4A — multi-vintage backtest
│   ├── censoring_test.py           # Phase 4B — censoring investigation
│   ├── recalibration.py            # Phase 4C — recalibration diagnostic
│   ├── visualizations.py           # Phase 6A — static report figures
│   └── build_dashboard.py          # Phase 6B — dashboard.html generator
├── docs/model_governance.md        # full findings, numbers, and caveats
├── data/processed/                 # parquet feature table (gitignored: data/raw/)
├── outputs/{metrics,figures}/      # every saved metric and chart
└── dashboard.html                  # standalone interactive results (repo root)
```

**To reproduce:** run the scripts above in order. Requires PySpark (Java 17 + a Hadoop `winutils` on Windows), pandas, scikit-learn, LightGBM, matplotlib, and Plotly (dashboard only, loaded via CDN — no install). Place the raw LendingClub CSV at `data/raw/loan.csv` before running `spark/feature_pipeline.py`.
