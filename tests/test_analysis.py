import pytest

from marketing_science.analysis import (
    estimate_experiment_lift,
    estimate_geo_incrementality,
    fit_marketing_mix,
    run_sql_examples,
    score_customer_model,
)
from marketing_science.data import (
    make_customer_data,
    make_experiment_data,
    make_geo_panel,
    make_weekly_marketing_data,
)


def test_mmm_recovers_positive_channel_effects_and_fit():
    result = fit_marketing_mix(make_weekly_marketing_data())
    assert result["r_squared"] > 0.8
    assert all(value["estimated_sales"] > 0 for value in result["channel_contributions"].values())
    assert result["coefficients"]["search_adstock"] == pytest.approx(3.8, abs=1.2)


def test_experiment_estimates_known_positive_absolute_lift():
    result = estimate_experiment_lift(make_experiment_data())
    assert result["absolute_lift"] == pytest.approx(0.025, abs=0.025)
    assert result["lift_ci_95"][0] < result["absolute_lift"] < result["lift_ci_95"][1]


def test_geo_did_recovers_injected_incrementality():
    result = estimate_geo_incrementality(make_geo_panel())
    assert result["incremental_sales_per_geo_week"] == pytest.approx(14, abs=3)
    assert result["ci_95"][0] < 14 < result["ci_95"][1]


def test_customer_model_beats_random_ranking():
    result = score_customer_model(make_customer_data())
    assert result["holdout_roc_auc"] > 0.62
    assert result["train_rows"] + result["test_rows"] == 5000


def test_sql_examples_execute_against_generated_tables():
    tables = {
        "weekly_marketing": make_weekly_marketing_data(),
        "experiment": make_experiment_data(),
        "geo_panel": make_geo_panel(),
        "customers": make_customer_data(),
    }
    from pathlib import Path

    results = run_sql_examples(tables, Path(__file__).parents[1] / "sql")
    assert set(results) == {"customer_cohorts", "experiment_summary", "monthly_media_performance"}
    assert len(results["experiment_summary"]) == 2
    assert results["monthly_media_performance"]
