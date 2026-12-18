"""Phases 5-10: Segmentation, clustering, profiling, and stability visualizations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib.patches as patches
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.config import get_logger, load_config, resolve_path
from src.visualization.plot_style import PALETTE, SEGMENT_COLORS, apply_civic_theme, save_figure

logger = get_logger(__name__)


def _draw_alluvial_sankey(
    mig_matrix: pd.DataFrame,
    out_path: Path,
    title: str = "Segment Migration Flow: Period 1 (2024) to Period 2 (2025)",
) -> Path:
    """Render a crisp publication-grade alluvial/Sankey flow diagram using matplotlib Bezier ribbons."""
    apply_civic_theme()
    fig, ax = plt.subplots(figsize=(12, 6.8))

    p1_labels = list(mig_matrix.index)
    p2_labels = list(mig_matrix.columns)
    total = float(mig_matrix.values.sum())

    color_map = {lbl: SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i, lbl in enumerate(p1_labels)}

    gap = 0.06 * total
    p1_totals = mig_matrix.sum(axis=1)
    p2_totals = mig_matrix.sum(axis=0)

    # Compute vertical box coordinates for Period 1 (x=0.15) and Period 2 (x=0.85)
    p1_boxes: Dict[str, tuple[float, float]] = {}
    y_cursor = 0.0
    for lbl in p1_labels:
        h = float(p1_totals[lbl])
        p1_boxes[lbl] = (y_cursor, y_cursor + h)
        y_cursor += h + gap

    p2_boxes: Dict[str, tuple[float, float]] = {}
    y_cursor = 0.0
    for lbl in p2_labels:
        h = float(p2_totals[lbl])
        p2_boxes[lbl] = (y_cursor, y_cursor + h)
        y_cursor += h + gap

    p1_offsets = {lbl: p1_boxes[lbl][0] for lbl in p1_labels}
    p2_offsets = {lbl: p2_boxes[lbl][0] for lbl in p2_labels}

    x1_right = 0.22
    x2_left = 0.78

    for src in p1_labels:
        for dst in p2_labels:
            val = float(mig_matrix.loc[src, dst])
            if val <= 0:
                continue
            y1_bot = p1_offsets[src]
            y1_top = y1_bot + val
            p1_offsets[src] = y1_top

            y2_bot = p2_offsets[dst]
            y2_top = y2_bot + val
            p2_offsets[dst] = y2_top

            cx1 = x1_right + 0.24
            cx2 = x2_left - 0.24
            verts = [
                (x1_right, y1_bot),
                (cx1, y1_bot),
                (cx2, y2_bot),
                (x2_left, y2_bot),
                (x2_left, y2_top),
                (cx2, y2_top),
                (cx1, y1_top),
                (x1_right, y1_top),
                (x1_right, y1_bot),
            ]
            codes = [
                MplPath.MOVETO,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.LINETO,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CLOSEPOLY,
            ]
            alpha = 0.30 if src == dst else 0.58
            patch = patches.PathPatch(
                MplPath(verts, codes),
                facecolor=color_map.get(src, PALETTE["slate"]),
                edgecolor="none",
                alpha=alpha,
            )
            ax.add_patch(patch)

    # Draw Period 1 & Period 2 stacked bars
    for lbl, (yb, yt) in p1_boxes.items():
        rect = patches.Rectangle((0.16, yb), 0.06, yt - yb, facecolor=color_map.get(lbl, PALETTE["navy"]), edgecolor="white", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(0.145, (yb + yt) / 2, f"{lbl}\n(n={int(p1_totals[lbl])})", ha="right", va="center", fontsize=9.5, fontweight="bold")

    for lbl, (yb, yt) in p2_boxes.items():
        rect = patches.Rectangle((0.78, yb), 0.06, yt - yb, facecolor=color_map.get(lbl, PALETTE["navy"]), edgecolor="white", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(0.855, (yb + yt) / 2, f"{lbl}\n(n={int(p2_totals[lbl])})", ha="left", va="center", fontsize=9.5, fontweight="bold")

    max_y = max(max(v[1] for v in p1_boxes.values()), max(v[1] for v in p2_boxes.values()))
    ax.text(0.19, max_y + gap * 0.6, "Period 1 (2024)", ha="center", va="bottom", fontsize=11, fontweight="bold", color=PALETTE["navy"])
    ax.text(0.81, max_y + gap * 0.6, "Period 2 (2025)", ha="center", va="bottom", fontsize=11, fontweight="bold", color=PALETTE["navy"])
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-gap * 0.3, max_y + gap * 1.4)
    ax.axis("off")
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=12)

    return save_figure(fig, out_path)


def generate_segmentation_charts(cfg: Dict[str, object] | None = None) -> Dict[str, Path]:
    """Generate all Phases 5-10 charts from saved tables and segmented parquets."""
    cfg = cfg or load_config()
    apply_civic_theme()
    charts_dir = resolve_path(cfg["outputs"]["charts_dir"])
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    charts_dir.mkdir(parents=True, exist_ok=True)

    seg_df = pd.read_parquet(resolve_path("data/processed/entity_segmented_final.parquet"))
    rfm_sum = pd.read_csv(tables_dir / "rfm_segment_summary.csv")
    eval_df = pd.read_csv(tables_dir / "kmeans_k_evaluation.csv")
    prof_df = pd.read_csv(tables_dir / "final_segment_profiles.csv")
    mig_matrix = pd.read_csv(tables_dir / "segment_migration_matrix.csv", index_col=0)
    per_seg_stab = pd.read_csv(tables_dir / "stability_per_segment.csv")

    paths: Dict[str, Path] = {}

    # 14. RFM Segmentation Overview
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    rfm_sorted = rfm_sum.sort_values("entity_count", ascending=True)
    axes[0].barh(rfm_sorted["rfm_segment"], rfm_sorted["entity_count"], color=PALETTE["sky"], alpha=0.9)
    axes[0].set_title("RFM-Style Segment Entity Distribution (n=594)")
    axes[0].set_xlabel("Number of Office-Service Entities")
    for idx, (_, row) in enumerate(rfm_sorted.iterrows()):
        axes[0].text(row["entity_count"] + 2, idx, f"{int(row['entity_count'])} ({row['entity_pct']}%)", va="center", fontsize=8.5)
    axes[0].set_xlim(0, rfm_sorted["entity_count"].max() * 1.25)

    score_melt = rfm_sum.melt(
        id_vars=["rfm_segment"],
        value_vars=["avg_r_score", "avg_f_score", "avg_v_score"],
        var_name="Dimension",
        value_name="Mean Score (1-5)",
    )
    score_melt["Dimension"] = score_melt["Dimension"].map(
        {"avg_r_score": "Recency (R)", "avg_f_score": "Frequency (F)", "avg_v_score": "Operational Value (V)"}
    )
    sns.barplot(data=score_melt, y="rfm_segment", x="Mean Score (1-5)", hue="Dimension", ax=axes[1], palette=[PALETTE["navy"], PALETTE["teal"], PALETTE["amber"]])
    axes[1].set_title("Mean R, F, and Operational Value Scores by RFM Segment")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, 5.3)
    axes[1].legend(title="Dimension", loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    plt.tight_layout()
    paths["14_rfm_segmentation_overview"] = save_figure(fig, charts_dir / "14_rfm_segmentation_overview.png")

    # 15. K-Means Elbow Method & Silhouette Score
    best_k = int(seg_df["cluster_id"].nunique())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o", linewidth=2.3, color=PALETTE["navy"])
    axes[0].axvline(best_k, color=PALETTE["coral"], linestyle="--", linewidth=1.6, label=f"Selected k = {best_k}")
    axes[0].set_title("K-Means Elbow Curve (Within-Cluster Sum of Squares)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_xticks(eval_df["k"])
    axes[0].legend()

    axes[1].plot(eval_df["k"], eval_df["silhouette_score"], marker="s", linewidth=2.3, color=PALETTE["teal"])
    axes[1].axvline(best_k, color=PALETTE["coral"], linestyle="--", linewidth=1.6, label=f"Selected k = {best_k}")
    axes[1].set_title("Silhouette Score Across Candidate Cluster Counts")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(eval_df["k"])
    axes[1].legend()
    plt.tight_layout()
    paths["15_kmeans_elbow_silhouette"] = save_figure(fig, charts_dir / "15_kmeans_elbow_silhouette.png")

    # 16. K-Means Cluster Distribution & 2D PCA Projection
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    seg_counts = seg_df["kmeans_segment"].value_counts()
    axes[0].bar(seg_counts.index, seg_counts.values, color=SEGMENT_COLORS[: len(seg_counts)], alpha=0.92)
    axes[0].set_title(f"K-Means Cluster Distribution (k={best_k}, n=594)")
    axes[0].set_ylabel("Number of Entities")
    axes[0].tick_params(axis="x", rotation=15)
    for i, (lbl, cnt) in enumerate(seg_counts.items()):
        axes[0].text(i, cnt + 4, f"{cnt} ({100*cnt/len(seg_df):.1f}%)", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, seg_counts.max() * 1.15)

    for i, seg_name in enumerate(seg_counts.index):
        sub = seg_df.loc[seg_df["kmeans_segment"] == seg_name]
        axes[1].scatter(
            sub["pca_1"],
            sub["pca_2"],
            label=seg_name,
            color=SEGMENT_COLORS[i % len(SEGMENT_COLORS)],
            alpha=0.72,
            s=42,
            edgecolors="white",
            linewidth=0.4,
        )
        axes[1].scatter(
            sub["pca_1"].mean(),
            sub["pca_2"].mean(),
            color=SEGMENT_COLORS[i % len(SEGMENT_COLORS)],
            marker="X",
            s=220,
            edgecolors="black",
            linewidth=1.4,
        )
    axes[1].set_title("2D PCA Projection of Behavioral Clusters (with Centroids)")
    axes[1].set_xlabel("Principal Component 1")
    axes[1].set_ylabel("Principal Component 2")
    axes[1].legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    paths["16_kmeans_pca_clusters"] = save_figure(fig, charts_dir / "16_kmeans_pca_clusters.png")

    # 17. Final Segment Operational KPI Profiles
    kpi_plot_df = prof_df[
        [
            "segment_name",
            "sla_breach_rate",
            "pending_application_rate",
            "grievance_rate",
            "grievance_closure_rate",
            "digital_channel_share",
            "growth_rate",
        ]
    ].copy()
    for col in kpi_plot_df.columns[1:]:
        kpi_plot_df[col] = kpi_plot_df[col] * 100.0
    kpi_melt = kpi_plot_df.melt(id_vars="segment_name", var_name="KPI", value_name="Percentage (%)")
    kpi_melt["KPI"] = kpi_melt["KPI"].map(
        {
            "sla_breach_rate": "SLA Breach %",
            "pending_application_rate": "Pending %",
            "grievance_rate": "Grievance %",
            "grievance_closure_rate": "Grievance Closure %",
            "digital_channel_share": "Digital Channel %",
            "growth_rate": "YoY Growth %",
        }
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.barplot(data=kpi_melt, x="KPI", y="Percentage (%)", hue="segment_name", palette=SEGMENT_COLORS[: len(prof_df)], ax=ax)
    ax.set_title("Operational KPI Comparison Across Final Behavioral Segments")
    ax.set_xlabel("Operational KPI")
    ax.set_ylabel("Rate / Percentage (%)")
    ax.legend(title="Final Segment", loc="upper right")
    paths["17_segment_kpi_profiles"] = save_figure(fig, charts_dir / "17_segment_kpi_profiles.png")

    # 18. Segment Migration Matrix & Retention Rate
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    sns.heatmap(mig_matrix, annot=True, fmt="d", cmap="Blues", ax=axes[0], cbar_kws={"label": "Entity Count"})
    axes[0].set_title("K-Means Segment Migration Matrix (Period 1 -> Period 2)")
    axes[0].set_xlabel("Period 2 (2025) Segment")
    axes[0].set_ylabel("Period 1 (2024) Segment")
    axes[0].tick_params(axis="x", rotation=18)

    km_stab = per_seg_stab.loc[per_seg_stab["model"] == "K-Means Behavioral Clustering"].sort_values("retention_pct", ascending=True)
    axes[1].barh(km_stab["period_1_segment"], km_stab["retention_pct"], color=PALETTE["teal"], alpha=0.9)
    axes[1].set_xlim(0, 118)
    axes[1].set_title("Segment Retention Rate (2024 to 2025)")
    axes[1].set_xlabel("Retention (%)")
    for idx, (_, row) in enumerate(km_stab.iterrows()):
        axes[1].text(row["retention_pct"] + 1.2, idx, f"{row['retention_pct']}%", va="center", fontweight="bold", fontsize=9)
    plt.tight_layout()
    paths["18_segment_migration_matrix"] = save_figure(fig, charts_dir / "18_segment_migration_matrix.png")

    # 19. Sankey / Alluvial Flow Visualization
    paths["19_segment_migration_sankey"] = _draw_alluvial_sankey(
        mig_matrix,
        charts_dir / "19_segment_migration_sankey.png",
    )

    logger.info("Generated %d segmentation & stability charts in %s", len(paths), charts_dir)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate segmentation and stability charts.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    generate_segmentation_charts(load_config(args.config))


if __name__ == "__main__":
    main()
