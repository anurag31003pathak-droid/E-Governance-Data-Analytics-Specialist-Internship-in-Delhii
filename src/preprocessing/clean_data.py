"""Phase 2: Data cleaning, business-rule standardization, and quality auditing."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.metadata import DISTRICTS, LEGACY_OFFICE_CODE_MAP, SERVICES
from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)

CANONICAL_DISTRICTS = {d["district"].lower(): d["district"] for d in DISTRICTS}
VALID_SERVICE_MAP = {s["service_type"].lower(): s for s in SERVICES}

STATUS_CLEAN_MAP: Dict[str, str] = {
    "closed": "Closed",
    "completed": "Closed",
    "done": "Closed",
    "resolved": "Closed",
    "pending": "Pending",
    "pendng": "Pending",
    "in progress": "Pending",
    "under review": "Pending",
    "open": "Open",
    "submitted": "Open",
    "rejected": "Rejected",
    "reject": "Rejected",
    "cancelled": "Cancelled",
    "canceled": "Cancelled",
}

CHANNEL_CLEAN_MAP: Dict[str, str] = {
    "web portal": "Web Portal",
    "web": "Web Portal",
    "online portal": "Web Portal",
    "mobile app": "Mobile App",
    "app": "Mobile App",
    "mobile": "Mobile App",
    "csc / facilitation center": "CSC / Facilitation Center",
    "csc": "CSC / Facilitation Center",
    "facilitation center": "CSC / Facilitation Center",
    "zonal counter": "Zonal Counter",
    "counter": "Zonal Counter",
    "walk-in": "Zonal Counter",
}


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse YYYY-MM-DD and DD/MM/YYYY date strings without losing valid rows."""
    s = series.astype("string").str.strip()
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    dmy_mask = iso.isna() & s.notna()
    if dmy_mask.any():
        iso.loc[dmy_mask] = pd.to_datetime(s.loc[dmy_mask], format="%d/%m/%Y", errors="coerce")
    return iso


def compute_missing_summary(df: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Return missing-value counts and percentages per column."""
    total = len(df)
    rows = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        rows.append(
            {
                "stage": stage,
                "column": col,
                "missing_count": miss,
                "missing_pct": round(100.0 * miss / max(total, 1), 4),
            }
        )
    return pd.DataFrame(rows)


def clean_service_requests(
    raw_df: pd.DataFrame,
    reference_date: str = "2025-12-31",
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    winsorize_quantile: float = 0.99,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Run deterministic end-to-end preprocessing and return (clean_df, quarantine_df, audit_tables)."""
    ref_ts = pd.Timestamp(reference_date)
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    audit_steps: List[Dict[str, object]] = []
    quarantine_parts: List[pd.DataFrame] = []

    missing_before = compute_missing_summary(raw_df, "Before Cleaning")
    raw_count = len(raw_df)
    raw_dups = int(raw_df["request_id"].duplicated(keep="first").sum())
    raw_legacy_offices = int(raw_df["office_code"].isin(LEGACY_OFFICE_CODE_MAP).sum())
    raw_neg_tat = int((pd.to_numeric(raw_df["turnaround_time"], errors="coerce") < 0).sum())

    df = raw_df.copy()

    # Step 1: Deduplicate by request_id
    before = len(df)
    dup_mask = df["request_id"].duplicated(keep="first")
    df = df.loc[~dup_mask].copy()
    audit_steps.append(
        {
            "step_order": 1,
            "operation": "Remove duplicate request_id records",
            "rows_before": before,
            "rows_affected": int(dup_mask.sum()),
            "rows_after": len(df),
            "rule": "Keep first occurrence of request_id",
        }
    )

    # Step 2: Parse request_date & quarantine invalid/out-of-window dates
    before = len(df)
    df["request_date_dt"] = _parse_mixed_dates(df["request_date"])
    valid_req_date = (
        df["request_date_dt"].notna()
        & (df["request_date_dt"] >= start_ts)
        & (df["request_date_dt"] <= end_ts)
    )
    bad_date_df = df.loc[~valid_req_date].copy()
    bad_date_df["quarantine_reason"] = "Invalid or out-of-window request_date"
    quarantine_parts.append(bad_date_df)
    df = df.loc[valid_req_date].copy()
    audit_steps.append(
        {
            "step_order": 2,
            "operation": "Parse mixed date formats & filter invalid/future request_date",
            "rows_before": before,
            "rows_affected": len(bad_date_df),
            "rows_after": len(df),
            "rule": f"Parse YYYY-MM-DD and DD/MM/YYYY; require {start_date} <= request_date <= {end_date}",
        }
    )

    # Step 3: Standardize district & service_type; quarantine unmapped metadata
    before = len(df)
    df["district"] = df["district"].astype("string").str.strip().str.lower().map(CANONICAL_DISTRICTS)
    df["service_type_norm"] = df["service_type"].astype("string").str.strip().str.lower()
    valid_meta = df["district"].notna() & df["service_type_norm"].isin(VALID_SERVICE_MAP)
    bad_meta_df = df.loc[~valid_meta].copy()
    bad_meta_df["quarantine_reason"] = "Missing or unrecognized district/service_type"
    quarantine_parts.append(bad_meta_df)
    df = df.loc[valid_meta].copy()
    df["service_type"] = df["service_type_norm"].map(lambda x: VALID_SERVICE_MAP[x]["service_type"])
    df.drop(columns=["service_type_norm"], inplace=True)
    audit_steps.append(
        {
            "step_order": 3,
            "operation": "Standardize district & service_type; quarantine missing metadata",
            "rows_before": before,
            "rows_affected": len(bad_meta_df),
            "rows_after": len(df),
            "rule": "Canonicalize casing/whitespace; require valid Delhi district & service_type",
        }
    )

    # Step 4: Map legacy office codes (pre-July 2024 reorganization)
    legacy_mask = df["office_code"].isin(LEGACY_OFFICE_CODE_MAP)
    n_legacy = int(legacy_mask.sum())
    df["office_code_raw"] = df["office_code"]
    df.loc[legacy_mask, "office_code"] = df.loc[legacy_mask, "office_code"].map(LEGACY_OFFICE_CODE_MAP)
    audit_steps.append(
        {
            "step_order": 4,
            "operation": "Crosswalk legacy office codes to current standardized office codes",
            "rows_before": len(df),
            "rows_affected": n_legacy,
            "rows_after": len(df),
            "rule": "Apply LEGACY_OFFICE_CODE_MAP for MCD-OLD-01..05",
        }
    )

    # Step 5: Standardize application_channel
    raw_chan_norm = df["application_channel"].astype("string").str.strip().str.lower()
    mapped_chan = raw_chan_norm.map(CHANNEL_CLEAN_MAP)
    n_chan_norm = int((df["application_channel"] != mapped_chan).sum())
    df["application_channel"] = mapped_chan.fillna("Zonal Counter")
    audit_steps.append(
        {
            "step_order": 5,
            "operation": "Standardize application_channel categorical values",
            "rows_before": len(df),
            "rows_affected": n_chan_norm,
            "rows_after": len(df),
            "rule": "Map variants to Web Portal, Mobile App, CSC / Facilitation Center, Zonal Counter",
        }
    )

    # Step 6: Parse closure_date & handle negative/invalid turnaround times
    df["closure_date_dt"] = _parse_mixed_dates(df["closure_date"])
    neg_tat_mask = df["closure_date_dt"].notna() & (df["closure_date_dt"] < df["request_date_dt"])
    n_neg_tat = int(neg_tat_mask.sum())
    df.loc[neg_tat_mask, "closure_date_dt"] = pd.NaT
    audit_steps.append(
        {
            "step_order": 6,
            "operation": "Invalidate negative turnaround dates (closure_date < request_date)",
            "rows_before": len(df),
            "rows_affected": n_neg_tat,
            "rows_after": len(df),
            "rule": "Nullify closure_date where closure_date < request_date; do not fabricate TAT",
        }
    )

    # Step 7: Standardize service_status with explicit business rules
    raw_stat_norm = df["service_status"].astype("string").str.strip().str.lower()
    mapped_stat = raw_stat_norm.map(STATUS_CLEAN_MAP)
    # Explicit rule: missing/N/A status is NEVER blindly marked Closed unless valid closure_date exists
    na_stat_mask = mapped_stat.isna()
    n_na_stat = int(na_stat_mask.sum())
    mapped_stat = mapped_stat.mask(na_stat_mask & df["closure_date_dt"].notna(), "Closed")
    mapped_stat = mapped_stat.mask(na_stat_mask & df["closure_date_dt"].isna(), "Pending")
    df["service_status"] = mapped_stat

    # Track Closed rows missing closure_date (corrupted closure logs)
    closed_no_date = (df["service_status"] == "Closed") & df["closure_date_dt"].isna()
    df["closure_missing_anomaly"] = closed_no_date.astype(np.int8)
    audit_steps.append(
        {
            "step_order": 7,
            "operation": "Standardize service_status with strict closure-date business rules",
            "rows_before": len(df),
            "rows_affected": n_na_stat + int(closed_no_date.sum()),
            "rows_after": len(df),
            "rule": "Map 5 canonical statuses; keep missing-closure-date Open/Pending unresolved; flag Closed without date",
        }
    )

    # Step 8: Compute valid turnaround_time_raw and service-wise winsorized turnaround_time_clean
    # Only calculate TAT when status is Closed/Rejected/Cancelled AND closure_date >= request_date
    resolved_with_date = df["service_status"].isin(["Closed", "Rejected", "Cancelled"]) & df["closure_date_dt"].notna()
    df["turnaround_time_raw"] = np.nan
    df.loc[resolved_with_date, "turnaround_time_raw"] = (
        df.loc[resolved_with_date, "closure_date_dt"] - df.loc[resolved_with_date, "request_date_dt"]
    ).dt.days.astype(float)
    # Preserve fractional day precision from raw turnaround_time when integer days match & raw >= 0
    raw_num = pd.to_numeric(df["turnaround_time"], errors="coerce")
    match_raw = resolved_with_date & raw_num.notna() & (raw_num >= 0) & (np.abs(np.ceil(raw_num) - df["turnaround_time_raw"]) <= 1.0)
    df.loc[match_raw, "turnaround_time_raw"] = raw_num.loc[match_raw]

    # Per-service upper winsorization at 99th percentile
    df["turnaround_time_clean"] = df["turnaround_time_raw"]
    outlier_rows: List[Dict[str, object]] = []
    total_winsorized = 0
    for srv, grp in df.groupby("service_type"):
        valid_vals = grp["turnaround_time_raw"].dropna()
        if len(valid_vals) == 0:
            continue
        p99 = float(valid_vals.quantile(winsorize_quantile))
        cap_mask = (df["service_type"] == srv) & (df["turnaround_time_raw"] > p99)
        n_capped = int(cap_mask.sum())
        total_winsorized += n_capped
        df.loc[cap_mask, "turnaround_time_clean"] = p99
        outlier_rows.append(
            {
                "service_type": srv,
                "valid_tat_count": int(len(valid_vals)),
                "p99_threshold_days": round(p99, 2),
                "max_raw_days": round(float(valid_vals.max()), 2),
                "winsorized_count": n_capped,
                "winsorized_pct": round(100.0 * n_capped / len(valid_vals), 3),
            }
        )

    audit_steps.append(
        {
            "step_order": 8,
            "operation": "Calculate valid turnaround time & winsorize per-service 99th percentile outliers",
            "rows_before": len(df),
            "rows_affected": total_winsorized,
            "rows_after": len(df),
            "rule": f"Compute TAT only with valid closure_date; cap > p{int(winsorize_quantile*100)} per service",
        }
    )

    # Step 9: Recompute SLA breach deterministically & standardize dates/dtypes
    # Only apply pending-age SLA breach to genuinely unresolved (Open/Pending) requests;
    # resolved records missing a valid closure_date cannot have SLA compliance fabricated.
    age_days = (ref_ts - df["request_date_dt"]).dt.days.astype(float)
    is_unresolved = df["service_status"].isin(["Open", "Pending"])
    df["sla_breached"] = np.where(
        df["turnaround_time_raw"].notna(),
        (df["turnaround_time_raw"] > df["sla_days"]).astype(float),
        np.where(is_unresolved, (age_days > df["sla_days"]).astype(float), np.nan),
    )

    df["request_date"] = df["request_date_dt"]
    df["closure_date"] = df["closure_date_dt"]
    df["request_year"] = df["request_date"].dt.year.astype(np.int16)
    df["request_month"] = df["request_date"].dt.to_period("M").astype(str)
    df["request_quarter"] = df["request_date"].dt.to_period("Q").astype(str)
    df["period_label"] = np.where(df["request_year"] == 2024, "Period 1 (2024)", "Period 2 (2025)")

    df.drop(columns=["request_date_dt", "closure_date_dt", "turnaround_time"], inplace=True)

    quarantine_df = pd.concat(quarantine_parts, ignore_index=True) if quarantine_parts else pd.DataFrame()
    missing_after = compute_missing_summary(df, "After Cleaning")
    missing_combined = pd.concat([missing_before, missing_after], ignore_index=True)

    # Before-and-after quality comparison summary
    before_after = pd.DataFrame(
        [
            {"metric": "Total Records", "before": raw_count, "after": len(df)},
            {"metric": "Duplicate request_id Records", "before": raw_dups, "after": int(df["request_id"].duplicated().sum())},
            {"metric": "Legacy Office Codes", "before": raw_legacy_offices, "after": int(df["office_code"].isin(LEGACY_OFFICE_CODE_MAP).sum())},
            {"metric": "Invalid / Negative TAT Records", "before": raw_neg_tat, "after": int((df["turnaround_time_raw"].dropna() < 0).sum())},
            {"metric": "Unstandardized Status Categories", "before": int(raw_df["service_status"].nunique(dropna=False)), "after": int(df["service_status"].nunique(dropna=False))},
            {"metric": "District Distinct Names", "before": int(raw_df["district"].nunique(dropna=True)), "after": int(df["district"].nunique(dropna=True))},
            {"metric": "Application Channel Distinct Names", "before": int(raw_df["application_channel"].nunique(dropna=True)), "after": int(df["application_channel"].nunique(dropna=True))},
            {"metric": "Quarantined Invalid Records", "before": 0, "after": len(quarantine_df)},
        ]
    )

    audit_tables = {
        "cleaning_audit_log": pd.DataFrame(audit_steps),
        "data_quality_before_after": before_after,
        "missing_value_analysis": missing_combined,
        "outlier_summary": pd.DataFrame(outlier_rows).sort_values("winsorized_count", ascending=False),
    }

    return df.reset_index(drop=True), quarantine_df.reset_index(drop=True), audit_tables


def run_preprocessing_pipeline(cfg: Dict[str, object] | None = None) -> pd.DataFrame:
    """Load raw parquet, run cleaning, save processed parquet & audit tables."""
    cfg = cfg or load_config()
    raw_path = resolve_path(cfg["data"]["raw_path"])
    clean_path = resolve_path(cfg["data"]["clean_path"])
    quarantine_path = resolve_path(cfg["data"]["quarantine_path"])
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])

    logger.info("Reading raw dataset from %s", raw_path)
    raw_df = pd.read_parquet(raw_path)

    clean_df, quarantine_df, audit_tables = clean_service_requests(
        raw_df=raw_df,
        reference_date=cfg["project"]["reference_date"],
        start_date=cfg["project"]["start_date"],
        end_date=cfg["project"]["end_date"],
        winsorize_quantile=float(cfg["cleaning"]["winsorize_upper_quantile"]),
    )

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(clean_path, index=False, compression="snappy")
    logger.info("Saved cleaned dataset (%d rows) to %s", len(clean_df), clean_path)

    if len(quarantine_df) > 0:
        quarantine_df.to_parquet(quarantine_path, index=False, compression="snappy")
        logger.info("Saved quarantined records (%d rows) to %s", len(quarantine_df), quarantine_path)

    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, tbl in audit_tables.items():
        tbl.to_csv(tables_dir / f"{name}.csv", index=False)
    logger.info("Saved preprocessing audit tables to %s", tables_dir)

    return clean_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw citizen service requests dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_preprocessing_pipeline(cfg)


if __name__ == "__main__":
    main()
