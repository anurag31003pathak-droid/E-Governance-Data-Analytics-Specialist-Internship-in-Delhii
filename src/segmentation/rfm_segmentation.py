"""Phase 5: Deterministic RFM-style behavioral segmentation."""

from __future__ import annotations

import argparse
from typing import Dict

import numpy as np
import pandas as pd

from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)

RFM_SEGMENT_DEFINITIONS: Dict[str, str] = {
    "Core High-Demand Leaders": "High request frequency, high operational priority/value, and strong recent demand momentum.",
    "At-Risk / Cooling Volume": "Established mid-to-high request volume whose recent demand momentum has lagged (R <= 2).",
    "Surging / Emerging Services": "Moderate-to-low cumulative volume but top-tier recent demand concentration requiring proactive scaling.",
    "Steady Backbone Services": "Consistent mid-to-high frequency queues maintaining healthy recent throughput.",
    "Low-Volume Statutory Services": "Lower-frequency niche or episodic statutory queues requiring consolidated shared-desk coverage.",
}


def _assign_rfm_segment(row: pd.Series) -> str:
    """Deterministic transparent rule-based mapping from R, F, V scores (1-5)."""
    r, f, v = int(row["r_score"]), int(row["f_score"]), int(row["v_score"])
    if f >= 4 and v >= 4 and r >= 3:
        return "Core High-Demand Leaders"
    if f >= 3 and r <= 2:
        return "At-Risk / Cooling Volume"
    if r >= 4 and f <= 3:
        return "Surging / Emerging Services"
    if f >= 3:
        return "Steady Backbone Services"
    return "Low-Volume Statutory Services"


def compute_rfm_segmentation(
    entity_df: pd.DataFrame,
    n_quantiles: int = 5,
    weights: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute quantile-based R, F, V scores and transparent RFM segments."""
    weights = weights or {"recency": 0.25, "frequency": 0.40, "value": 0.35}
    df = entity_df.copy()

    # Recency: lower mean_recency_days = more recent demand = higher score (5)
    r_rank = df["mean_recency_days"].rank(method="first", ascending=False)
    f_rank = df["frequency"].rank(method="first", ascending=True)
    v_rank = df["operational_value"].rank(method="first", ascending=True)

    labels_asc = list(range(1, n_quantiles + 1))
    df["r_score"] = pd.qcut(r_rank, q=n_quantiles, labels=labels_asc).astype(int)
    df["f_score"] = pd.qcut(f_rank, q=n_quantiles, labels=labels_asc).astype(int)
    df["v_score"] = pd.qcut(v_rank, q=n_quantiles, labels=labels_asc).astype(int)

    df["rfm_composite_score"] = (
        weights["recency"] * df["r_score"]
        + weights["frequency"] * df["f_score"]
        + weights["value"] * df["v_score"]
    ).round(3)
    df["rfv_code"] = (
        df["r_score"].astype(str) + "-" + df["f_score"].astype(str) + "-" + df["v_score"].astype(str)
    )
    df["rfm_segment"] = df.apply(_assign_rfm_segment, axis=1)
    return df


def run_rfm_pipeline(cfg: Dict[str, object] | None = None) -> pd.DataFrame:
    """Run RFM segmentation on full entity dataset and save tables."""
    cfg = cfg or load_config()
    ent_path = resolve_path(cfg["data"]["entity_features_path"])
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    ent_df = pd.read_parquet(ent_path)
    rfm_df = compute_rfm_segmentation(
        ent_df,
        n_quantiles=int(cfg["rfm"]["n_quantiles"]),
        weights=cfg["rfm"]["weights"],
    )

    rfm_df.to_parquet(resolve_path("data/processed/entity_rfm_segmented.parquet"), index=False)

    summary = (
        rfm_df.groupby("rfm_segment", as_index=False)
        .agg(
            entity_count=("entity_id", "count"),
            total_requests=("frequency", "sum"),
            avg_r_score=("r_score", "mean"),
            avg_f_score=("f_score", "mean"),
            avg_v_score=("v_score", "mean"),
            avg_tat_days=("avg_turnaround_time", "mean"),
            sla_breach_rate=("sla_breach_rate", "mean"),
            grievance_rate=("grievance_rate", "mean"),
            pending_rate=("pending_request_rate", "mean"),
        )
        .sort_values("entity_count", ascending=False)
    )
    summary["entity_pct"] = (100.0 * summary["entity_count"] / len(rfm_df)).round(2)
    summary["volume_pct"] = (100.0 * summary["total_requests"] / summary["total_requests"].sum()).round(2)
    summary["business_meaning"] = summary["rfm_segment"].map(RFM_SEGMENT_DEFINITIONS)
    summary.to_csv(tables_dir / "rfm_segment_summary.csv", index=False)

    logger.info("RFM segmentation complete (%d segments across %d entities)", summary.shape[0], len(rfm_df))
    return rfm_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RFM-style segmentation.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    run_rfm_pipeline(load_config(args.config))


if __name__ == "__main__":
    main()
