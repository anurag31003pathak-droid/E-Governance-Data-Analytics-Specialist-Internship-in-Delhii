"""Phase 4: Run EDA summary tables and chart generation."""

from __future__ import annotations

import argparse
from typing import Dict

import pandas as pd

from src.utils.config import get_logger, load_config, resolve_path
from src.visualization.eda_plots import generate_eda_charts

logger = get_logger(__name__)


def run_eda_pipeline(cfg: Dict[str, object] | None = None) -> Dict[str, object]:
    """Generate EDA summary tables and 13 analytical visualizations."""
    cfg = cfg or load_config()
    raw_df = pd.read_parquet(resolve_path(cfg["data"]["raw_path"]))
    clean_df = pd.read_parquet(resolve_path(cfg["data"]["clean_path"]))
    entity_df = pd.read_parquet(resolve_path(cfg["data"]["entity_features_path"]))
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    charts_dir = resolve_path(cfg["outputs"]["charts_dir"])

    missing_df = pd.read_csv(tables_dir / "missing_value_analysis.csv")

    # Key summary tables for reporting & dashboard
    district_summary = (
        clean_df.groupby("district", as_index=False)
        .agg(
            total_requests=("request_id", "count"),
            closed_requests=("service_status", lambda s: int((s == "Closed").sum())),
            pending_requests=("service_status", lambda s: int(s.isin(["Open", "Pending"]).sum())),
            avg_tat_days=("turnaround_time_clean", "mean"),
            median_tat_days=("turnaround_time_clean", "median"),
            sla_breach_rate=("sla_breached", "mean"),
            grievance_rate=("grievance_flag", "mean"),
        )
        .sort_values("total_requests", ascending=False)
    )
    district_summary.to_csv(tables_dir / "eda_district_summary.csv", index=False)

    dept_summary = (
        clean_df.groupby("department", as_index=False)
        .agg(
            total_requests=("request_id", "count"),
            avg_tat_days=("turnaround_time_clean", "mean"),
            median_tat_days=("turnaround_time_clean", "median"),
            sla_breach_rate=("sla_breached", "mean"),
            grievance_rate=("grievance_flag", "mean"),
            pending_rate=("service_status", lambda s: float(s.isin(["Open", "Pending"]).mean())),
        )
        .sort_values("total_requests", ascending=False)
    )
    dept_summary.to_csv(tables_dir / "eda_department_summary.csv", index=False)

    service_summary = (
        clean_df.groupby(["department", "service_type", "sla_days", "service_priority"], as_index=False)
        .agg(
            total_requests=("request_id", "count"),
            avg_tat_days=("turnaround_time_clean", "mean"),
            median_tat_days=("turnaround_time_clean", "median"),
            sla_breach_rate=("sla_breached", "mean"),
            grievance_rate=("grievance_flag", "mean"),
            pending_rate=("service_status", lambda s: float(s.isin(["Open", "Pending"]).mean())),
        )
        .sort_values("total_requests", ascending=False)
    )
    service_summary.to_csv(tables_dir / "eda_service_summary.csv", index=False)

    monthly_summary = (
        clean_df.groupby("request_month", as_index=False)
        .agg(
            total_requests=("request_id", "count"),
            avg_tat_days=("turnaround_time_clean", "mean"),
            sla_breach_rate=("sla_breached", "mean"),
            grievance_rate=("grievance_flag", "mean"),
        )
        .sort_values("request_month")
    )
    monthly_summary.to_csv(tables_dir / "eda_monthly_summary.csv", index=False)

    chart_paths = generate_eda_charts(
        raw_df=raw_df,
        clean_df=clean_df,
        entity_df=entity_df,
        missing_df=missing_df,
        charts_dir=charts_dir,
    )
    logger.info("Generated %d EDA charts in %s", len(chart_paths), charts_dir)
    return {
        "district_summary": district_summary,
        "dept_summary": dept_summary,
        "service_summary": service_summary,
        "monthly_summary": monthly_summary,
        "chart_paths": chart_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA analysis and generate charts.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    run_eda_pipeline(load_config(args.config))


if __name__ == "__main__":
    main()
