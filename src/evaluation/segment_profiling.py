"""Phase 8 & 9: Complete segment profiling and measurable business recommendations."""

from __future__ import annotations

import argparse
from typing import Dict, List

import pandas as pd

from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def _characterize_behavior(row: pd.Series, overall: pd.Series) -> str:
    """Create an objective data-backed summary of behavioral traits for a segment."""
    traits: List[str] = []
    if row["avg_frequency_per_entity"] >= overall["avg_frequency_per_entity"] * 1.15:
        traits.append("High per-unit demand volume")
    elif row["avg_frequency_per_entity"] <= overall["avg_frequency_per_entity"] * 0.85:
        traits.append("Lower per-unit demand density")

    if row["sla_breach_rate"] >= overall["sla_breach_rate"] + 0.08:
        traits.append("elevated SLA breach & delay strain")
    elif row["sla_breach_rate"] <= overall["sla_breach_rate"] - 0.08:
        traits.append("strong SLA compliance")

    if row["digital_channel_share"] >= overall["digital_channel_share"] + 0.06:
        traits.append("high digital self-service adoption")
    elif row["digital_channel_share"] <= overall["digital_channel_share"] - 0.06:
        traits.append("heavy reliance on counter/CSC channels")

    if row["growth_rate"] >= overall["growth_rate"] + 0.12:
        traits.append("rapid YoY volume acceleration")

    if row["grievance_rate"] >= overall["grievance_rate"] + 0.03:
        traits.append("high citizen grievance incidence")

    return "; ".join(traits).capitalize() if traits else "Balanced mid-range operational metrics."


def build_segment_profiles(df: pd.DataFrame, segment_col: str = "kmeans_segment", id_col: str = "cluster_id") -> pd.DataFrame:
    """Generate the comprehensive 14+ column Phase 8 segment profile table using exact denominators."""
    total_entities = len(df)
    total_volume = float(df["frequency"].sum())

    overall = pd.Series(
        {
            "avg_frequency_per_entity": df["frequency"].mean(),
            "sla_breach_rate": df["sla_breach_count"].sum() / max(df["sla_eligible_count"].sum(), 1)
            if "sla_breach_count" in df.columns
            else df["sla_breach_rate"].mean(),
            "digital_channel_share": df["digital_count"].sum() / max(df["frequency"].sum(), 1)
            if "digital_count" in df.columns
            else df["digital_channel_share"].mean(),
            "growth_rate": df["yoy_growth_rate"].mean()
            if "yoy_growth_rate" in df.columns
            else df["request_growth_rate"].mean(),
            "grievance_rate": df["grievance_count"].sum() / max(df["frequency"].sum(), 1)
            if "grievance_count" in df.columns
            else df["grievance_rate"].mean(),
        }
    )

    has_denom_cols = {"tat_sum", "tat_valid_count", "sla_breach_count", "sla_eligible_count"}.issubset(df.columns)
    growth_col = "yoy_growth_rate" if "yoy_growth_rate" in df.columns else "request_growth_rate"

    if has_denom_cols:
        grp = df.groupby([id_col, segment_col], as_index=False).agg(
            entity_count=("entity_id", "count"),
            service_request_volume=("frequency", "sum"),
            avg_frequency_per_entity=("frequency", "mean"),
            tat_sum=("tat_sum", "sum"),
            tat_valid_count=("tat_valid_count", "sum"),
            median_turnaround_time=("median_turnaround_time", "median"),
            tat_to_sla_ratio=("tat_to_sla_ratio", "mean"),
            sla_breach_count=("sla_breach_count", "sum"),
            sla_eligible_count=("sla_eligible_count", "sum"),
            pending_count=("pending_count", "sum"),
            grievance_count=("grievance_count", "sum"),
            grievance_closed_count=("grievance_closed_count", "sum"),
            digital_count=("digital_count", "sum"),
            growth_rate=(growth_col, "mean"),
        )
        grp["avg_turnaround_time"] = grp["tat_sum"] / grp["tat_valid_count"].clip(lower=1)
        grp["sla_breach_rate"] = grp["sla_breach_count"] / grp["sla_eligible_count"].clip(lower=1)
        grp["pending_application_rate"] = grp["pending_count"] / grp["service_request_volume"].clip(lower=1)
        grp["grievance_rate"] = grp["grievance_count"] / grp["service_request_volume"].clip(lower=1)
        grp["grievance_closure_rate"] = grp["grievance_closed_count"] / grp["grievance_count"].clip(lower=1)
        grp["digital_channel_share"] = grp["digital_count"] / grp["service_request_volume"].clip(lower=1)
    else:
        grp = df.groupby([id_col, segment_col], as_index=False).agg(
            entity_count=("entity_id", "count"),
            service_request_volume=("frequency", "sum"),
            avg_frequency_per_entity=("frequency", "mean"),
            avg_turnaround_time=("avg_turnaround_time", "mean"),
            median_turnaround_time=("median_turnaround_time", "median"),
            tat_to_sla_ratio=("tat_to_sla_ratio", "mean"),
            sla_breach_rate=("sla_breach_rate", "mean"),
            pending_application_rate=("pending_request_rate", "mean"),
            grievance_rate=("grievance_rate", "mean"),
            grievance_closure_rate=("grievance_closure_rate", "mean"),
            growth_rate=(growth_col, "mean"),
            digital_channel_share=("digital_channel_share", "mean"),
        )

    grp.rename(columns={id_col: "segment_id", segment_col: "segment_name"}, inplace=True)
    grp["pct_total_entities"] = (100.0 * grp["entity_count"] / total_entities).round(2)
    grp["pct_total_volume"] = (100.0 * grp["service_request_volume"] / total_volume).round(2)
    grp["key_behavioral_characteristics"] = grp.apply(lambda r: _characterize_behavior(r, overall), axis=1)

    ordered_cols = [
        "segment_id",
        "segment_name",
        "entity_count",
        "pct_total_entities",
        "service_request_volume",
        "pct_total_volume",
        "avg_turnaround_time",
        "median_turnaround_time",
        "tat_to_sla_ratio",
        "sla_breach_rate",
        "pending_application_rate",
        "grievance_rate",
        "grievance_closure_rate",
        "growth_rate",
        "digital_channel_share",
        "key_behavioral_characteristics",
    ]
    return grp[ordered_cols].sort_values("service_request_volume", ascending=False).reset_index(drop=True)


def build_business_recommendations(profile_df: pd.DataFrame) -> pd.DataFrame:
    """Create concrete, measurable recommendations anchored to each segment's actual KPIs."""
    recs: List[Dict[str, object]] = []
    for _, row in profile_df.iterrows():
        name = str(row["segment_name"])
        sla_pct = round(float(row["sla_breach_rate"]) * 100, 1)
        pend_pct = round(float(row["pending_application_rate"]) * 100, 1)
        griev_pct = round(float(row["grievance_rate"]) * 100, 1)
        gclose_pct = round(float(row["grievance_closure_rate"]) * 100, 1)
        dig_pct = round(float(row["digital_channel_share"]) * 100, 1)
        growth_pct = round(float(row["growth_rate"]) * 100, 1)
        tat_sla = round(float(row["tat_to_sla_ratio"]), 2)

        if "Digital Performers" in name:
            recs.append(
                {
                    "segment_name": name,
                    "existing_problem": (
                        f"Handles {row['pct_total_volume']:.1f}% of municipal demand across {int(row['entity_count'])} units; "
                        f"although SLA breach is relatively low ({sla_pct}%), peak-hour digital surges risk degrading latency and maintaining {griev_pct}% grievance incidence."
                    ),
                    "recommended_action": "Deploy auto-approval API rules and straight-through processing (STP) for low-risk renewals and certificates.",
                    "implementation_strategy": "Automate rule-based document verification via DigiLocker integration and route only flagged exceptions to human officers.",
                    "estimated_implementation_cost": "Medium Cost Band (Planning assumption: IT workflow API configuration & QA testing)",
                    "expected_operational_benefit": "Frees 20–30% of frontline officer capacity in Tier-01/digitized hubs for reallocation to strained queues.",
                    "measurable_kpi": "SLA Breach Rate & Straight-Through Digital Completion Rate",
                    "target_improvement": f"Reduce SLA breach rate from {sla_pct}% to <= {max(12.0, round(sla_pct - 5.0, 1))}% and lift digital share above {min(85.0, round(dig_pct + 8.0, 1))}%.",
                    "implementation_timeline": "3–6 Months (Phase 1 Quick Win)",
                }
            )
        elif "SLA-Strained" in name or "Bottleneck" in name:
            recs.append(
                {
                    "segment_name": name,
                    "existing_problem": (
                        f"Severe operational bottleneck: {sla_pct}% SLA breach rate, {tat_sla}x TAT-to-SLA ratio, "
                        f"{pend_pct}% pending backlog, and +{growth_pct}% demand growth outstripping local office capacity."
                    ),
                    "recommended_action": "Institute dynamic cross-office workload balancing and automated T-48h SLA escalation alerts.",
                    "implementation_strategy": "Pool digital verification queues across overloaded outer-district offices (e.g., North East, Shahdara, South West) to under-utilized desks and trigger supervisor alerts at 75% SLA elapsed.",
                    "estimated_implementation_cost": "Low-to-Medium Cost Band (Planning assumption: Queue routing rules + temporary task-force reallocation)",
                    "expected_operational_benefit": "Eliminates single-office queue starvation, cuts aging backlog, and reduces citizen grievance escalations.",
                    "measurable_kpi": "SLA Breach Rate & Pending Application Rate",
                    "target_improvement": f"Reduce SLA breach rate by 15 percentage points (from {sla_pct}% to <= {round(sla_pct - 15.0, 1)}%) and cut pendency from {pend_pct}% to <= {max(8.0, round(pend_pct - 6.0, 1))}%.",
                    "implementation_timeline": "0–6 Months (Immediate Priority Intervention)",
                }
            )
        else:
            recs.append(
                {
                    "segment_name": name,
                    "existing_problem": (
                        f"High citizen friction ({griev_pct}% grievance rate, {gclose_pct}% grievance closure) and elevated {sla_pct}% SLA breach "
                        f"driven by low digital channel adoption ({dig_pct}%) and manual counter/CSC handoffs."
                    ),
                    "recommended_action": "Standardize assisted CSC/counter intake checklists and launch SMS/WhatsApp status tracking with mandatory grievance SLA.",
                    "implementation_strategy": "Mandate pre-submission document validation at CSC/Zonal counters to prevent back-and-forth rejections and enforce a 5-day grievance closure SLA.",
                    "estimated_implementation_cost": "Low Cost Band (Planning assumption: SOP training for counter staff + SMS gateway templates)",
                    "expected_operational_benefit": "Cuts repeat visits, improves grievance closure consistency, and shifts routine inquiries to self-service status tracking.",
                    "measurable_kpi": "Grievance Closure Rate & Digital/Assisted-Digital Adoption",
                    "target_improvement": f"Increase grievance closure rate from {gclose_pct}% to >= 88.0% and reduce grievance rate from {griev_pct}% to <= {max(10.0, round(griev_pct - 5.0, 1))}%.",
                    "implementation_timeline": "3–9 Months (Operational Standardization Wave)",
                }
            )
    return pd.DataFrame(recs)


def run_profiling_and_recommendations(cfg: Dict[str, object] | None = None) -> Dict[str, pd.DataFrame]:
    """Generate segment profile tables and business recommendations."""
    cfg = cfg or load_config()
    seg_path = resolve_path("data/processed/entity_segmented_final.parquet")
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(seg_path)
    km_profile = build_segment_profiles(df, segment_col="kmeans_segment", id_col="cluster_id")
    km_profile.to_csv(tables_dir / "final_segment_profiles.csv", index=False)

    # Also save RFM profile with identical schema for completeness
    df["rfm_id"] = pd.factorize(df["rfm_segment"], sort=True)[0]
    rfm_profile = build_segment_profiles(df, segment_col="rfm_segment", id_col="rfm_id")
    rfm_profile.to_csv(tables_dir / "rfm_segment_profiles_full.csv", index=False)

    recs_df = build_business_recommendations(km_profile)
    recs_df.to_csv(tables_dir / "business_recommendations.csv", index=False)

    logger.info("Generated segment profiles (%d segments) and recommendations.", len(km_profile))
    return {"kmeans_profile": km_profile, "rfm_profile": rfm_profile, "recommendations": recs_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate segment profiles and business recommendations.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    run_profiling_and_recommendations(load_config(args.config))


if __name__ == "__main__":
    main()
