"""Phase 10: Cross-period segment stability and migration analysis (2024 vs. 2025)."""

from __future__ import annotations

import argparse
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from src.segmentation.kmeans_clustering import (
    assign_cluster_names,
    prepare_scaled_matrix,
    screen_features,
)
from src.segmentation.rfm_segmentation import compute_rfm_segmentation
from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def align_clusters_hungarian(
    centroids_p1: np.ndarray,
    centroids_p2: np.ndarray,
) -> Dict[int, int]:
    """Align Period 2 cluster IDs to Period 1 cluster IDs via minimum centroid distance."""
    dist_mat = cdist(centroids_p1, centroids_p2, metric="euclidean")
    row_ind, col_ind = linear_sum_assignment(dist_mat)
    # Mapping: p2_cluster_id -> matched p1_cluster_id
    return {int(c2): int(c1) for c1, c2 in zip(row_ind, col_ind)}


def compute_migration_metrics(
    merged: pd.DataFrame,
    col_p1: str,
    col_p2: str,
    model_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Compute migration matrix, per-segment stability, and overall retention metrics."""
    mig_matrix = pd.crosstab(merged[col_p1], merged[col_p2], rownames=["Period 1"], colnames=["Period 2"])
    retained_mask = merged[col_p1] == merged[col_p2]
    n_total = len(merged)
    n_retained = int(retained_mask.sum())
    n_migrated = n_total - n_retained

    per_seg_rows = []
    for seg, grp in merged.groupby(col_p1):
        ret = int((grp[col_p1] == grp[col_p2]).sum())
        tot = len(grp)
        per_seg_rows.append(
            {
                "model": model_name,
                "period_1_segment": seg,
                "p1_entities": tot,
                "retained_entities": ret,
                "migrated_out_entities": tot - ret,
                "retention_pct": round(100.0 * ret / tot, 2),
                "migration_pct": round(100.0 * (tot - ret) / tot, 2),
            }
        )
    per_seg_df = pd.DataFrame(per_seg_rows).sort_values("retention_pct", ascending=False)

    overall = {
        "model": model_name,
        "total_entities": n_total,
        "retained_entities": n_retained,
        "migrated_entities": n_migrated,
        "retention_pct": round(100.0 * n_retained / n_total, 2),
        "migration_pct": round(100.0 * n_migrated / n_total, 2),
        "most_stable_segment": str(per_seg_df.iloc[0]["period_1_segment"]),
        "most_unstable_segment": str(per_seg_df.iloc[-1]["period_1_segment"]),
    }
    return mig_matrix, per_seg_df, overall


def run_stability_analysis(cfg: Dict[str, object] | None = None) -> Dict[str, object]:
    """Run independent Period 1 (2024) and Period 2 (2025) segmentation & compare migration."""
    cfg = cfg or load_config()
    p1_df = pd.read_parquet(resolve_path(cfg["data"]["entity_features_p1_path"]))
    p2_df = pd.read_parquet(resolve_path(cfg["data"]["entity_features_p2_path"]))
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Load full-model selected features and k so methodology is identical across periods
    full_seg = pd.read_parquet(resolve_path("data/processed/entity_segmented_final.parquet"))
    best_k = int(full_seg["cluster_id"].nunique())
    seed = int(cfg["project"]["random_seed"])
    n_init = int(cfg["clustering"]["n_init"])
    max_iter = int(cfg["clustering"]["max_iter"])

    selected_features, log_cols, _ = screen_features(
        full_seg, corr_threshold=float(cfg["clustering"]["correlation_threshold"])
    )

    # --- K-Means Period 1 & Period 2 fitted independently ---
    X1, _ = prepare_scaled_matrix(p1_df, selected_features, log_cols)
    X2, _ = prepare_scaled_matrix(p2_df, selected_features, log_cols)

    km1 = KMeans(n_clusters=best_k, random_state=seed, n_init=n_init, max_iter=max_iter)
    km2 = KMeans(n_clusters=best_k, random_state=seed, n_init=n_init, max_iter=max_iter)
    c1 = km1.fit_predict(X1)
    c2_raw = km2.fit_predict(X2)

    # Align Period 1 labels to full-model centroids for consistent taxonomy,
    # then align Period 2 cluster labels to Period 1 via Hungarian centroid matching
    full_km_path = resolve_path(cfg["outputs"]["models_dir"]) / "kmeans_model.joblib"
    if full_km_path.exists():
        import joblib
        full_km = joblib.load(full_km_path)
        full_name_map = (
            full_seg[["cluster_id", "kmeans_segment"]]
            .drop_duplicates()
            .set_index("cluster_id")["kmeans_segment"]
            .to_dict()
        )
        p1_to_full = align_clusters_hungarian(full_km.cluster_centers_, km1.cluster_centers_)
        c1_aligned = pd.Series(c1).map(p1_to_full).to_numpy()
        p2_to_full = align_clusters_hungarian(full_km.cluster_centers_, km2.cluster_centers_)
        c2_aligned = pd.Series(c2_raw).map(p2_to_full).to_numpy()
        p1_df = p1_df.copy()
        p2_df = p2_df.copy()
        p1_df["cluster_id_p1"] = c1_aligned
        p2_df["cluster_id_p2"] = c2_aligned
        p1_df["kmeans_seg_p1"] = p1_df["cluster_id_p1"].map(full_name_map)
        p2_df["kmeans_seg_p2"] = p2_df["cluster_id_p2"].map(full_name_map)
    else:
        align_map = align_clusters_hungarian(km1.cluster_centers_, km2.cluster_centers_)
        c2_aligned = pd.Series(c2_raw).map(align_map).to_numpy()
        p1_df = p1_df.copy()
        p2_df = p2_df.copy()
        p1_df["cluster_id_p1"] = c1
        p2_df["cluster_id_p2"] = c2_aligned
        p1_name_map = assign_cluster_names(p1_df, cluster_col="cluster_id_p1")
        p1_df["kmeans_seg_p1"] = p1_df["cluster_id_p1"].map(p1_name_map)
        p2_df["kmeans_seg_p2"] = p2_df["cluster_id_p2"].map(p1_name_map)

    # --- RFM Period 1 & Period 2 fitted independently ---
    rfm1 = compute_rfm_segmentation(p1_df, n_quantiles=int(cfg["rfm"]["n_quantiles"]), weights=cfg["rfm"]["weights"])
    rfm2 = compute_rfm_segmentation(p2_df, n_quantiles=int(cfg["rfm"]["n_quantiles"]), weights=cfg["rfm"]["weights"])
    p1_df["rfm_seg_p1"] = rfm1["rfm_segment"]
    p2_df["rfm_seg_p2"] = rfm2["rfm_segment"]

    merged = p1_df[
        [
            "entity_id",
            "office_code",
            "district",
            "department",
            "service_type",
            "kmeans_seg_p1",
            "rfm_seg_p1",
            "frequency",
            "sla_breach_rate",
            "avg_turnaround_time",
            "digital_channel_share",
        ]
    ].merge(
        p2_df[
            [
                "entity_id",
                "kmeans_seg_p2",
                "rfm_seg_p2",
                "frequency",
                "sla_breach_rate",
                "avg_turnaround_time",
                "digital_channel_share",
            ]
        ],
        on="entity_id",
        suffixes=("_p1", "_p2"),
    )
    merged["kmeans_migrated"] = merged["kmeans_seg_p1"] != merged["kmeans_seg_p2"]
    merged["rfm_migrated"] = merged["rfm_seg_p1"] != merged["rfm_seg_p2"]
    merged["sla_breach_delta"] = (merged["sla_breach_rate_p2"] - merged["sla_breach_rate_p1"]).round(4)
    merged["volume_delta_pct"] = (
        100.0 * (merged["frequency_p2"] - merged["frequency_p1"]) / np.maximum(merged["frequency_p1"], 1)
    ).round(2)

    km_matrix, km_per_seg, km_overall = compute_migration_metrics(
        merged, "kmeans_seg_p1", "kmeans_seg_p2", "K-Means Behavioral Clustering"
    )
    rfm_matrix, rfm_per_seg, rfm_overall = compute_migration_metrics(
        merged, "rfm_seg_p1", "rfm_seg_p2", "RFM-Style Rule Segmentation"
    )

    overall_df = pd.DataFrame([km_overall, rfm_overall])
    per_seg_all = pd.concat([km_per_seg, rfm_per_seg], ignore_index=True)

    # Migration drivers by transition path (K-Means)
    drivers_df = (
        merged.groupby(["kmeans_seg_p1", "kmeans_seg_p2"], as_index=False)
        .agg(
            entity_count=("entity_id", "count"),
            avg_volume_delta_pct=("volume_delta_pct", "mean"),
            avg_sla_breach_delta=("sla_breach_delta", "mean"),
            top_district=("district", lambda s: s.value_counts().index[0]),
            top_department=("department", lambda s: s.value_counts().index[0]),
        )
        .sort_values("entity_count", ascending=False)
    )

    merged.to_parquet(resolve_path("data/processed/entity_migration_results.parquet"), index=False)
    km_matrix.to_csv(tables_dir / "segment_migration_matrix.csv")
    rfm_matrix.to_csv(tables_dir / "rfm_migration_matrix.csv")
    overall_df.to_csv(tables_dir / "stability_overall_summary.csv", index=False)
    per_seg_all.to_csv(tables_dir / "stability_per_segment.csv", index=False)
    drivers_df.to_csv(tables_dir / "migration_drivers.csv", index=False)

    logger.info(
        "Stability analysis complete: K-Means retention=%.2f%%, RFM retention=%.2f%%",
        km_overall["retention_pct"],
        rfm_overall["retention_pct"],
    )
    return {
        "merged": merged,
        "km_matrix": km_matrix,
        "rfm_matrix": rfm_matrix,
        "overall_df": overall_df,
        "per_seg_df": per_seg_all,
        "drivers_df": drivers_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-period segment stability & migration analysis.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    run_stability_analysis(load_config(args.config))


if __name__ == "__main__":
    main()
