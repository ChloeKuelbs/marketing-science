"""Generate synthetic data and run the complete marketing-science demo."""

import json
from pathlib import Path

from marketing_science.analysis import (
    estimate_experiment_lift,
    estimate_geo_incrementality,
    fit_marketing_mix,
    run_sql_examples,
    score_customer_model,
    write_report,
)
from marketing_science.data import (
    make_customer_data,
    make_experiment_data,
    make_geo_panel,
    make_weekly_marketing_data,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "data" / "generated"
    output.mkdir(parents=True, exist_ok=True)
    weekly = make_weekly_marketing_data()
    experiment = make_experiment_data()
    geo_panel = make_geo_panel()
    customers = make_customer_data()
    tables = {
        "weekly_marketing": weekly,
        "experiment": experiment,
        "geo_panel": geo_panel,
        "customers": customers,
    }
    filenames = {
        "weekly_marketing": "weekly_marketing.csv",
        "experiment": "experiment.csv",
        "geo_panel": "geo_panel.csv",
        "customers": "customers.csv",
    }
    for table_name, frame in tables.items():
        frame.to_csv(output / filenames[table_name], index=False)

    report = {
        "data_notice": "All data is deterministic and synthetic; estimates are demonstrations, not business findings.",
        "marketing_mix_model": fit_marketing_mix(weekly),
        "randomized_experiment": estimate_experiment_lift(experiment),
        "geo_incrementality": estimate_geo_incrementality(geo_panel),
        "customer_response_model": score_customer_model(customers),
        "sql_examples": run_sql_examples(tables, root / "sql"),
        "generated_csv_directory": "data/generated/",
    }
    report_path = output / "demo_report.json"
    write_report(report, report_path)
    print(json.dumps(report, indent=2))
    print(f"\nSaved report to {report_path.relative_to(root)}")


if __name__ == "__main__":
    main()
