"""Deterministic synthetic datasets with known generating effects."""

import numpy as np
import pandas as pd


def make_weekly_marketing_data(weeks: int = 156, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    week_index = np.arange(weeks)
    dates = pd.date_range("2022-01-03", periods=weeks, freq="W-MON")
    seasonal = np.sin(2 * np.pi * week_index / 52)
    promo = rng.binomial(1, 0.16, weeks)
    price_index = 1 + 0.04 * np.sin(2 * np.pi * week_index / 26) + rng.normal(0, 0.012, weeks)
    search_spend = rng.uniform(5, 14, weeks) * (1 + 0.14 * seasonal)
    social_spend = rng.uniform(3, 10, weeks) * (1 - 0.08 * seasonal)
    video_spend = rng.uniform(2, 8, weeks)
    search_adstock = _geometric_adstock(search_spend, 0.35)
    social_adstock = _geometric_adstock(social_spend, 0.55)
    video_adstock = _geometric_adstock(video_spend, 0.70)
    sales = (
        210 + 0.22 * week_index + 16 * seasonal + 18 * promo
        - 95 * (price_index - 1)
        + 3.8 * search_adstock + 3.0 * social_adstock + 2.4 * video_adstock
        + rng.normal(0, 8, weeks)
    )
    return pd.DataFrame({
        "week_start": dates,
        "sales": sales,
        "price_index": price_index,
        "promo": promo,
        "search_spend": search_spend,
        "social_spend": social_spend,
        "video_spend": video_spend,
    })


def make_experiment_data(users: int = 6000, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    treatment = rng.binomial(1, 0.5, users)
    baseline = rng.binomial(1, 0.12, users)
    conversion_probability = np.clip(0.12 + 0.025 * treatment, 0, 1)
    converted = rng.binomial(1, conversion_probability)
    return pd.DataFrame({
        "user_id": np.arange(1, users + 1),
        "variant": np.where(treatment == 1, "treatment", "control"),
        "treatment": treatment,
        "baseline_segment": baseline,
        "converted": converted,
    })


def make_geo_panel(geos: int = 24, weeks: int = 40, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    treated_geos = set(range(geos // 2))
    rows = []
    for geo in range(geos):
        geo_baseline = rng.normal(180, 22)
        for week in range(weeks):
            treated = int(geo in treated_geos)
            post = int(week >= weeks // 2)
            sales = (
                geo_baseline + 0.8 * week + 5 * np.sin(2 * np.pi * week / 13)
                + 14 * treated * post + rng.normal(0, 7)
            )
            rows.append((f"geo_{geo:02d}", week, treated, post, sales))
    return pd.DataFrame(rows, columns=["geo_id", "week", "treated", "post", "sales"])


def make_customer_data(customers: int = 5000, seed: int = 41) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 61, customers)
    visits = rng.poisson(3.2, customers)
    email_clicks = rng.poisson(1.4, customers)
    average_order = np.clip(rng.normal(58, 19, customers), 8, None)
    discount_affinity = rng.beta(2.2, 3.8, customers)
    log_odds = (
        -2.0 + 0.09 * visits + 0.20 * email_clicks
        + 0.012 * (average_order - 58) + 1.3 * discount_affinity
        + 0.008 * tenure
    )
    probability = 1 / (1 + np.exp(-log_odds))
    converted = rng.binomial(1, probability)
    return pd.DataFrame({
        "customer_id": np.arange(1, customers + 1),
        "tenure_months": tenure,
        "visits_30d": visits,
        "email_clicks_90d": email_clicks,
        "average_order_value": average_order,
        "discount_affinity": discount_affinity,
        "converted": converted,
    })


def geometric_adstock(values: pd.Series, decay: float) -> pd.Series:
    return pd.Series(_geometric_adstock(values.to_numpy(), decay), index=values.index)


def _geometric_adstock(values: np.ndarray, decay: float) -> np.ndarray:
    result = np.empty(len(values), dtype=float)
    carryover = 0.0
    for index, value in enumerate(values):
        carryover = value + decay * carryover
        result[index] = carryover
    return result
