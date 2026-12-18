"""Phase 3: Entity-level behavioral feature engineering."""

from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np
import pandas as pd

from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)

FEATURE_DICTIONARY: List[Dict[str, str]] = [
    {"feature": "entity_id", "type": "identifier", "definition": "Unique Office x Service Delivery Unit key (office_code__service_type)"},
    {"feature": "recency_days", "type": "RFM-Recency", "definition": "Calendar days between reference_date and latest request_date"},
    {"feature": "mean_recency_days", "type": "RFM-Recency", "definition": "Mean age (days) of requests relative to reference_date; lower indicates more recent demand surge"},
    {"feature": "recent_90d_share", "type": "RFM-Recency", "definition": "Proportion of requests received in the final 90 days of the observation window"},
    {"feature": "frequency", "type": "RFM-Frequency", "definition": "Total number of valid service requests handled by the entity"},
    {"feature": "operational_value", "type": "RFM-Value", "definition": "Non-monetary operational value proxy: sum(service_value_weight) across all requests (Critical=4, High=3, Medium=2, Standard=1)"},
    {"feature": "monthly_demand", "type": "Demand", "definition": "Average monthly request volume across the observation window"},
    {"feature": "request_growth_rate", "type": "Demand", "definition": "Annualized monthly OLS demand trend slope normalized by mean monthly volume (12 * slope / mean)"},
    {"feature": "seasonal_demand_cv", "type": "Seasonality", "definition": "Coefficient of variation of quarterly request counts (std / mean)"},
    {"feature": "peak_quarter_share", "type": "Seasonality", "definition": "Share of total requests occurring in the entity's highest-demand quarter"},
    {"feature": "avg_turnaround_time", "type": "Efficiency", "definition": "Mean winsorized turnaround time (days) among resolved requests with valid closure dates"},
    {"feature": "median_turnaround_time", "type": "Efficiency", "definition": "Median winsorized turnaround time (days) among resolved requests"},
    {"feature": "tat_to_sla_ratio", "type": "Efficiency", "definition": "Ratio of avg_turnaround_time to statutory sla_days (normalized delay intensity)"},
    {"feature": "sla_breach_rate", "type": "Compliance", "definition": "Share of requests exceeding statutory sla_days (resolved TAT > SLA or open age > SLA)"},
    {"feature": "grievance_rate", "type": "Citizen Friction", "definition": "Share of requests that generated a citizen grievance escalation"},
    {"feature": "grievance_closure_rate", "type": "Citizen Friction", "definition": "Share of lodged grievances successfully closed (1.0 when zero grievances exist)"},
    {"feature": "pending_request_rate", "type": "Backlog", "definition": "Share of requests remaining in Open or Pending status at period end"},
    {"feature": "service_completion_rate", "type": "Throughput", "definition": "Share of requests in Closed status"},
    {"feature": "digital_channel_share", "type": "Channel Mix", "definition": "Share of requests submitted via Web Portal or Mobile App"},
]


def build_entity_features(
    clean_df: pd.DataFrame,
    reference_date: str | pd.Timestamp,
    period_start: str | pd.Timestamp | None = None,
    min_requests: int = 1,
) -> pd.DataFrame:
    """Aggregate request-level cleaned data into (office_code, service_type) entity features."""
    ref_ts = pd.Timestamp(reference_date)
    df = clean_df.copy()

    if period_start is not None:
        start_ts = pd.Timestamp(period_start)
        df = df.loc[(df["request_date"] >= start_ts) & (df["request_date"] <= ref_ts)].copy()
    else:
        start_ts = df["request_date"].min()
        df = df.loc[df["request_date"] <= ref_ts].copy()

    if df.empty:
        return pd.DataFrame()

    # Prevent future leakage when slicing an earlier sub-period (e.g. Period 1 ending 2024-12-31)
    future_closed = df["closure_date"].notna() & (df["closure_date"] > ref_ts)
    if future_closed.any():
        df.loc[future_closed, "service_status"] = "Pending"
        df.loc[future_closed, "closure_date"] = pd.NaT
        df.loc[future_closed, "turnaround_time_raw"] = np.nan
        df.loc[future_closed, "turnaround_time_clean"] = np.nan
        age = (ref_ts - df.loc[future_closed, "request_date"]).dt.days.astype(float)
        df.loc[future_closed, "sla_breached"] = (age > df.loc[future_closed, "sla_days"]).astype(float)

    n_months = max(1.0, ((ref_ts - start_ts).days + 1) / 30.4375)
    recent_90_ts = ref_ts - pd.Timedelta(days=90)

    df["entity_id"] = df["office_code"] + "__" + df["service_type"]
    df["age_to_ref"] = (ref_ts - df["request_date"]).dt.days.astype(float)
    df["is_recent_90d"] = (df["request_date"] > recent_90_ts).astype(np.int8)
    df["is_closed"] = (df["service_status"] == "Closed").astype(np.int8)
    df["is_pending_or_open"] = df["service_status"].isin(["Open", "Pending"]).astype(np.int8)
    df["is_digital"] = df["application_channel"].isin(["Web Portal", "Mobile App"]).astype(np.int8)
    df["grievance_closed_filled"] = df["grievance_closed"].fillna(0.0)
    df["sla_eligible"] = df["sla_breached"].notna().astype(np.int8)
    df["sla_breach_filled"] = df["sla_breached"].fillna(0.0)
    df["tat_valid_flag"] = df["turnaround_time_clean"].notna().astype(np.int8)
    df["tat_filled"] = df["turnaround_time_clean"].fillna(0.0)
    df["quarter_key"] = df["request_date"].dt.to_period("Q").astype(str)

    grouped = df.groupby(["entity_id", "office_code", "district", "department", "service_type"], as_index=False)
    ent = grouped.agg(
        sla_days=("sla_days", "first"),
        service_priority=("service_priority", "first"),
        service_value_weight=("service_value_weight", "first"),
        frequency=("request_id", "count"),
        operational_value=("service_value_weight", "sum"),
        max_request_date=("request_date", "max"),
        mean_recency_days=("age_to_ref", "mean"),
        recent_90d_count=("is_recent_90d", "sum"),
        avg_turnaround_time=("turnaround_time_clean", "mean"),
        median_turnaround_time=("turnaround_time_clean", "median"),
        tat_sum=("tat_filled", "sum"),
        tat_valid_count=("tat_valid_flag", "sum"),
        sla_breach_rate=("sla_breached", "mean"),
        sla_breach_count=("sla_breach_filled", "sum"),
        sla_eligible_count=("sla_eligible", "sum"),
        grievance_count=("grievance_flag", "sum"),
        grievance_closed_count=("grievance_closed_filled", "sum"),
        closed_count=("is_closed", "sum"),
        pending_count=("is_pending_or_open", "sum"),
        digital_count=("is_digital", "sum"),
    )

    ent["recency_days"] = (ref_ts - ent["max_request_date"]).dt.days.astype(int)
    ent["recent_90d_share"] = ent["recent_90d_count"] / ent["frequency"]
    ent["monthly_demand"] = ent["frequency"] / n_months

    # Unified annualized monthly OLS trend slope across all active months in window
    df["ym_period"] = df["request_date"].dt.to_period("M")
    all_months = sorted(df["ym_period"].unique())
    m_idx_map = {p: i for i, p in enumerate(all_months)}
    df["m_idx"] = df["ym_period"].map(m_idx_map)
    m_counts = df.groupby(["entity_id", "m_idx"], as_index=False)["request_id"].count().rename(columns={"request_id": "cnt"})
    # Reindex over complete monthly grid per entity so zero-count months are included accurately
    grid = pd.MultiIndex.from_product([ent["entity_id"].unique(), range(len(all_months))], names=["entity_id", "m_idx"])
    m_full = m_counts.set_index(["entity_id", "m_idx"]).reindex(grid, fill_value=0).reset_index()
    t_vals = np.arange(len(all_months), dtype=float)
    t_centered = t_vals - t_vals.mean()
    denom_t = float(np.sum(t_centered ** 2))
    if denom_t > 0:
        piv = m_full.pivot(index="entity_id", columns="m_idx", values="cnt")[list(range(len(all_months)))]
        y_mat = piv.to_numpy(dtype=float)
        y_mean = np.maximum(y_mat.mean(axis=1), 1e-9)
        slopes = (y_mat @ t_centered) / denom_t
        growth_series = pd.Series(12.0 * slopes / y_mean, index=piv.index, name="request_growth_rate")
        ent = ent.merge(growth_series.reset_index(), on="entity_id", how="left")
    else:
        ent["request_growth_rate"] = 0.0

    ent["tat_to_sla_ratio"] = ent["avg_turnaround_time"] / ent["sla_days"]
    ent["grievance_rate"] = ent["grievance_count"] / ent["frequency"]
    ent["grievance_closure_rate"] = np.where(
        ent["grievance_count"] > 0,
        ent["grievance_closed_count"] / ent["grievance_count"],
        1.0,
    )
    ent["pending_request_rate"] = ent["pending_count"] / ent["frequency"]
    ent["service_completion_rate"] = ent["closed_count"] / ent["frequency"]
    ent["digital_channel_share"] = ent["digital_count"] / ent["frequency"]

    # Quarterly seasonality features per entity
    q_counts = (
        df.groupby(["entity_id", "quarter_key"], as_index=False)["request_id"]
        .count()
        .rename(columns={"request_id": "q_count"})
    )
    q_stats = q_counts.groupby("entity_id", as_index=False).agg(
        q_mean=("q_count", "mean"),
        q_std=("q_count", "std"),
        q_max=("q_count", "max"),
        q_total=("q_count", "sum"),
    )
    q_stats["seasonal_demand_cv"] = (q_stats["q_std"].fillna(0.0) / np.maximum(q_stats["q_mean"], 1e-9)).round(4)
    q_stats["peak_quarter_share"] = (q_stats["q_max"] / np.maximum(q_stats["q_total"], 1)).round(4)

    ent = ent.merge(q_stats[["entity_id", "seasonal_demand_cv", "peak_quarter_share"]], on="entity_id", how="left")
    ent = ent.loc[ent["frequency"] >= min_requests].copy()

    # Fill rare edge-case missing TAT with service median if any small entity had 0 resolved records
    if ent["avg_turnaround_time"].isna().any():
        srv_med = ent.groupby("service_type")["avg_turnaround_time"].transform("median")
        ent["avg_turnaround_time"] = ent["avg_turnaround_time"].fillna(srv_med)
        ent["median_turnaround_time"] = ent["median_turnaround_time"].fillna(srv_med)
        ent["tat_to_sla_ratio"] = ent["avg_turnaround_time"] / ent["sla_days"]

    ent.drop(columns=["max_request_date", "recent_90d_count"], inplace=True)
    return ent.sort_values(["office_code", "service_type"]).reset_index(drop=True)


def run_feature_engineering(cfg: Dict[str, object] | None = None) -> Dict[str, pd.DataFrame]:
    """Generate full-window, Period 1, and Period 2 entity feature tables."""
    cfg = cfg or load_config()
    clean_path = resolve_path(cfg["data"]["clean_path"])
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading cleaned dataset from %s", clean_path)
    clean_df = pd.read_parquet(clean_path)
    min_req = int(cfg["features"]["min_requests_per_entity"])

    ent_full = build_entity_features(
        clean_df,
        reference_date=cfg["project"]["reference_date"],
        period_start=cfg["project"]["start_date"],
        min_requests=min_req,
    )
    ent_p1 = build_entity_features(
        clean_df,
        reference_date=cfg["project"]["period_1_end"],
        period_start=cfg["project"]["period_1_start"],
        min_requests=max(5, min_req // 2),
    )
    ent_p2 = build_entity_features(
        clean_df,
        reference_date=cfg["project"]["period_2_end"],
        period_start=cfg["project"]["period_2_start"],
        min_requests=max(5, min_req // 2),
    )

    # For full window, also compute explicit YoY 2025 vs 2024 growth column for profiling
    yoy = (
        clean_df.groupby(["office_code", "service_type", "request_year"])["request_id"]
        .count()
        .unstack(fill_value=0)
    )
    if 2024 in yoy.columns and 2025 in yoy.columns:
        yoy["yoy_growth_rate"] = (yoy[2025] - yoy[2024]) / np.maximum(yoy[2024], 1)
        yoy = yoy[["yoy_growth_rate"]].reset_index()
        ent_full = ent_full.merge(yoy, on=["office_code", "service_type"], how="left")
    else:
        ent_full["yoy_growth_rate"] = ent_full["request_growth_rate"]

    full_path = resolve_path(cfg["data"]["entity_features_path"])
    p1_path = resolve_path(cfg["data"]["entity_features_p1_path"])
    p2_path = resolve_path(cfg["data"]["entity_features_p2_path"])
    full_path.parent.mkdir(parents=True, exist_ok=True)

    ent_full.to_parquet(full_path, index=False)
    ent_p1.to_parquet(p1_path, index=False)
    ent_p2.to_parquet(p2_path, index=False)

    # Save feature dictionary and summary statistics
    pd.DataFrame(FEATURE_DICTIONARY).to_csv(tables_dir / "feature_definitions.csv", index=False)
    num_cols = ent_full.select_dtypes(include=[np.number]).columns
    ent_full[num_cols].describe().T.round(4).to_csv(tables_dir / "feature_summary_stats.csv")

    logger.info(
        "Engineered entity features: full=%d, period1=%d, period2=%d",
        len(ent_full),
        len(ent_p1),
        len(ent_p2),
    )
    return {"full": ent_full, "period1": ent_p1, "period2": ent_p2}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build entity-level behavioral features.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    run_feature_engineering(load_config(args.config))


if __name__ == "__main__":
    main()
