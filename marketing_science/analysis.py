"""Marketing measurement and customer-model examples."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marketing_science.data import geometric_adstock


MEDIA_CHANNELS = {
    "search": ("search_spend", 0.35),
    "social": ("social_spend", 0.55),
    "video": ("video_spend", 0.70),
}


def fit_marketing_mix(data: pd.DataFrame) -> dict:
    """Fit an interpretable OLS mix model with geometric media carryover."""
    design = pd.DataFrame(index=data.index)
    design["trend"] = range(len(data))
    design["annual_seasonality"] = np.sin(2 * np.pi * np.arange(len(data)) / 52)
    design["promo"] = data["promo"]
    design["price_index"] = data["price_index"]
    for channel, (spend_column, decay) in MEDIA_CHANNELS.items():
        design[f"{channel}_adstock"] = geometric_adstock(data[spend_column], decay)

    model = sm.OLS(data["sales"], sm.add_constant(design)).fit(cov_type="HC3")
    contributions = {}
    for channel in MEDIA_CHANNELS:
        effect = model.params[f"{channel}_adstock"] * design[f"{channel}_adstock"].sum()
        contributions[channel] = {
            "estimated_sales": float(effect),
            "share_of_observed_sales": float(effect / data["sales"].sum()),
        }
    return {
        "r_squared": float(model.rsquared),
        "coefficients": {key: float(value) for key, value in model.params.items()},
        "channel_contributions": contributions,
    }


def estimate_experiment_lift(data: pd.DataFrame) -> dict:
    """Estimate intent-to-treat conversion lift with HC2 robust uncertainty."""
    model = sm.OLS(data["converted"], sm.add_constant(data["treatment"])).fit(cov_type="HC2")
    lower, upper = model.conf_int().loc["treatment"]
    return {
        "control_rate": float(data.loc[data["treatment"] == 0, "converted"].mean()),
        "treatment_rate": float(data.loc[data["treatment"] == 1, "converted"].mean()),
        "absolute_lift": float(model.params["treatment"]),
        "lift_ci_95": [float(lower), float(upper)],
        "p_value": float(model.pvalues["treatment"]),
        "users": int(len(data)),
    }


def estimate_geo_incrementality(data: pd.DataFrame) -> dict:
    """Estimate the treated-by-post difference-in-differences effect."""
    model = smf.ols("sales ~ treated * post + C(geo_id) + C(week)", data=data).fit(cov_type="HC1")
    term = "treated:post"
    lower, upper = model.conf_int().loc[term]
    return {
        "incremental_sales_per_geo_week": float(model.params[term]),
        "ci_95": [float(lower), float(upper)],
        "p_value": float(model.pvalues[term]),
        "design": "two-way fixed-effects difference-in-differences",
    }


def score_customer_model(data: pd.DataFrame) -> dict:
    """Train a leakage-conscious response propensity model and report holdout AUC."""
    features = [
        "tenure_months", "visits_30d", "email_clicks_90d",
        "average_order_value", "discount_affinity",
    ]
    train_x, test_x, train_y, test_y = train_test_split(
        data[features], data["converted"], test_size=0.25,
        random_state=19, stratify=data["converted"],
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(test_x)[:, 1]
    return {
        "holdout_roc_auc": float(roc_auc_score(test_y, probabilities)),
        "train_rows": int(len(train_x)),
        "test_rows": int(len(test_x)),
        "positive_rate": float(data["converted"].mean()),
    }


def run_sql_examples(tables: dict[str, pd.DataFrame], sql_directory: Path) -> dict:
    connection = duckdb.connect()
    try:
        for name, frame in tables.items():
            connection.register(name, frame)
        results = {}
        for query_path in sorted(sql_directory.glob("*.sql")):
            query_result = connection.execute(query_path.read_text()).df()
            results[query_path.stem] = json.loads(query_result.to_json(orient="records", date_format="iso"))
        return results
    finally:
        connection.close()


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
