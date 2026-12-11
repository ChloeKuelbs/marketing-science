# Marketing Science Lab

A reproducible project demonstrating marketing mix modeling, causal measurement, experiment design, customer response modeling, and analytical SQL. Every dataset is generated locally from documented synthetic mechanisms; there are no customer records, third-party data, or claims about real campaign performance.

## What it demonstrates

- **Marketing mix modeling:** geometric adstock features, trend/seasonality/promotion/price controls, robust OLS, and channel contribution estimates.
- **Causal inference and incrementality:** randomized intent-to-treat conversion lift with robust confidence intervals, plus a geo holdout difference-in-differences model with geo and week fixed effects.
- **Marketing experiments:** reproducible 50/50 assignment, conversion outcomes, lift, uncertainty, and a baseline-segment balance check in SQL.
- **Customer ML:** a standardized logistic-regression response model with a stratified holdout and ROC AUC; post-outcome fields are excluded from predictors.
- **SQL:** DuckDB queries for monthly channel performance, experiment summaries, and customer tenure cohorts.
- **Python:** pandas, NumPy, statsmodels, scikit-learn, and DuckDB, with deterministic data generation and automated tests.

## Run

Python 3.9 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m marketing_science
pytest
```

The demo writes generated CSVs and `demo_report.json` to `data/generated/` (ignored by Git), runs the SQL examples in DuckDB, and prints a JSON summary. Re-running it with the same code produces the same data and results.

## Data and methods

| Dataset | Rows | Purpose |
| --- | ---: | --- |
| Weekly marketing | 156 | Sales, channel spend, price, promotion, trend, and annual seasonality for the mix model |
| Experiment | 6,000 | Randomized treatment/control assignments and binary conversion outcomes |
| Geo panel | 960 | 24 geographies over 40 weeks, with a known post-period treatment effect |
| Customers | 5,000 | Synthetic behavioral and tenure features with a generated conversion target |

`marketing_science/data.py` contains the data-generating processes and fixed seeds. `marketing_science/analysis.py` holds the estimators. SQL files run against in-memory DuckDB tables registered by the CLI.

## Interpretation and limitations

These are teaching examples, not production-ready causal claims or budget recommendations. The mix model is a deliberately compact OLS demonstration, not a fully specified Bayesian MMM: it omits model-selection uncertainty, saturation curves, carryover uncertainty, and calibration against experiments. The geo DiD example assumes parallel trends and no spillovers; its synthetic setup does not validate those assumptions for a real deployment. Experiment analysis is an unadjusted intent-to-treat estimate and does not address interference, noncompliance, or sequential monitoring. The customer classifier demonstrates predictive evaluation, not treatment-effect targeting; propensity scores are not incremental impact. Real work would require data-quality checks, privacy review, power analysis, diagnostics, and decision-specific validation.

## Structure

```text
marketing_science/    Data generation, estimators, and runnable demo
sql/                  DuckDB cohort, experiment, and media queries
tests/                Method and SQL behavior checks
data/generated/       Local-only outputs created by the demo
```
