"""Phase 4: Exploratory Data Analysis visualization suite (13 charts)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.visualization.plot_style import PALETTE, apply_civic_theme, save_figure


def generate_eda_charts(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    entity_df: pd.DataFrame,
    missing_df: pd.DataFrame,
    charts_dir: str | Path,
) -> Dict[str, Path]:
    """Generate all 13 required EDA charts and return saved file paths."""
    apply_civic_theme()
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Service request distribution
    srv_counts = clean_df["service_type"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    bars = ax.barh(srv_counts.index, srv_counts.values, color=PALETTE["navy"], alpha=0.9)
    ax.set_title("Service Request Volume by Service Type (2024–2025)")
    ax.set_xlabel("Total Cleaned Requests")
    ax.set_ylabel("Service Type")
    for b in bars:
        ax.text(b.get_width() + 800, b.get_y() + b.get_height() / 2, f"{int(b.get_width()):,}", va="center", fontsize=8.5)
    ax.set_xlim(0, srv_counts.max() * 1.15)
    paths["01_service_request_distribution"] = save_figure(fig, out_dir / "01_service_request_distribution.png")

    # 2. District-wise request distribution
    dist_agg = (
        clean_df.groupby("district", as_index=False)
        .agg(requests=("request_id", "count"), breach_rate=("sla_breached", "mean"))
        .sort_values("requests", ascending=False)
    )
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=dist_agg, x="district", y="requests", color=PALETTE["sky"], ax=ax1)
    ax1.set_title("District-Wise Citizen Request Volume & SLA Breach Rate")
    ax1.set_xlabel("Delhi District")
    ax1.set_ylabel("Total Requests", color=PALETTE["sky"])
    ax1.tick_params(axis="x", rotation=30)
    ax2 = ax1.twinx()
    ax2.plot(range(len(dist_agg)), dist_agg["breach_rate"] * 100, color=PALETTE["coral"], marker="o", linewidth=2.2, label="SLA Breach %")
    ax2.set_ylabel("SLA Breach Rate (%)", color=PALETTE["coral"])
    ax2.grid(False)
    ax2.legend(loc="upper right")
    paths["02_district_request_distribution"] = save_figure(fig, out_dir / "02_district_request_distribution.png")

    # 3. Department-wise service demand
    dept_agg = (
        clean_df.groupby(["department", "application_channel"])["request_id"]
        .count()
        .unstack(fill_value=0)
    )
    dept_agg = dept_agg.loc[dept_agg.sum(axis=1).sort_values(ascending=True).index]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    dept_agg.plot(kind="barh", stacked=True, ax=ax, color=[PALETTE["teal"], PALETTE["sky"], PALETTE["amber"], PALETTE["slate"]])
    ax.set_title("Department-Wise Service Demand by Application Channel")
    ax.set_xlabel("Total Requests")
    ax.set_ylabel("Municipal Department")
    ax.legend(title="Channel", loc="lower right")
    paths["03_department_demand"] = save_figure(fig, out_dir / "03_department_demand.png")

    # 4. Office-wise turnaround time (normalized TAT-to-SLA & avg TAT)
    off_agg = (
        entity_df.groupby("office_code", as_index=False)
        .agg(
            avg_tat=("avg_turnaround_time", "mean"),
            tat_to_sla=("tat_to_sla_ratio", "mean"),
            sla_breach=("sla_breach_rate", "mean"),
        )
        .sort_values("tat_to_sla", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    colors = [PALETTE["coral"] if r > 1.0 else PALETTE["teal"] for r in off_agg["tat_to_sla"]]
    ax.bar(off_agg["office_code"], off_agg["tat_to_sla"], color=colors, alpha=0.9)
    ax.axhline(1.0, color=PALETTE["navy"], linestyle="--", linewidth=1.4, label="Statutory SLA Parity (Ratio = 1.0)")
    ax.set_title("Office-Wise Mean Turnaround-to-SLA Ratio Across 33 Zonal Offices")
    ax.set_xlabel("Zonal Office Code")
    ax.set_ylabel("Mean (Turnaround Time / SLA Days)")
    ax.tick_params(axis="x", rotation=70, labelsize=8)
    ax.legend()
    paths["04_office_turnaround_time"] = save_figure(fig, out_dir / "04_office_turnaround_time.png")

    # 5. Monthly service request trends
    monthly = (
        clean_df.groupby(["request_month", "service_status"])["request_id"]
        .count()
        .unstack(fill_value=0)
        .sort_index()
    )
    monthly["Total"] = monthly.sum(axis=1)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(monthly.index, monthly["Total"], marker="o", linewidth=2.4, color=PALETTE["navy"], label="Total Requests")
    if "Closed" in monthly.columns:
        ax.plot(monthly.index, monthly["Closed"], marker="s", linewidth=1.8, linestyle="--", color=PALETTE["teal"], label="Closed Requests")
    ax.set_title("Monthly Citizen Service Request Volume Trend (Jan 2024 – Dec 2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Monthly Requests")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    paths["05_monthly_request_trends"] = save_figure(fig, out_dir / "05_monthly_request_trends.png")

    # 6. Seasonal demand patterns by quarter & department
    q_dept = (
        clean_df.assign(quarter_num="Q" + clean_df["request_date"].dt.quarter.astype(str))
        .groupby(["department", "quarter_num"])["request_id"]
        .count()
        .unstack(fill_value=0)
    )
    q_share = q_dept.div(q_dept.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.heatmap(q_share, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "% of Annual Dept Demand"})
    ax.set_title("Seasonal Demand Patterns: Quarterly Share (%) by Department")
    ax.set_xlabel("Calendar Quarter")
    ax.set_ylabel("Municipal Department")
    paths["06_seasonal_demand_patterns"] = save_figure(fig, out_dir / "06_seasonal_demand_patterns.png")

    # 7. SLA breach distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    srv_breach = (
        clean_df.groupby("service_type")["sla_breached"].mean().sort_values(ascending=True) * 100
    )
    axes[0].barh(srv_breach.index, srv_breach.values, color=PALETTE["coral"], alpha=0.88)
    axes[0].set_title("SLA Breach Rate (%) by Service Type")
    axes[0].set_xlabel("SLA Breach Rate (%)")
    axes[1].hist(entity_df["sla_breach_rate"] * 100, bins=24, color=PALETTE["amber"], edgecolor="white", alpha=0.9)
    axes[1].axvline(entity_df["sla_breach_rate"].mean() * 100, color=PALETTE["navy"], linestyle="--", linewidth=1.6, label=f"Mean: {entity_df['sla_breach_rate'].mean()*100:.1f}%")
    axes[1].set_title("Distribution of SLA Breach Rate Across 594 Entities")
    axes[1].set_xlabel("Entity SLA Breach Rate (%)")
    axes[1].set_ylabel("Number of Entities")
    axes[1].legend()
    plt.tight_layout()
    paths["07_sla_breach_distribution"] = save_figure(fig, out_dir / "07_sla_breach_distribution.png")

    # 8. Grievance closure analysis
    g_df = clean_df.loc[clean_df["grievance_flag"] == 1]
    g_dept = (
        clean_df.groupby("department", as_index=False)
        .agg(grievance_rate=("grievance_flag", "mean"))
    )
    g_close = (
        g_df.groupby("department", as_index=False)
        .agg(grievance_closure_rate=("grievance_closed", "mean"))
    )
    g_merged = g_dept.merge(g_close, on="department").sort_values("grievance_rate", ascending=False)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(g_merged))
    w = 0.38
    ax.bar(x - w / 2, g_merged["grievance_rate"] * 100, width=w, color=PALETTE["coral"], label="Grievance Incidence Rate (%)")
    ax.bar(x + w / 2, g_merged["grievance_closure_rate"] * 100, width=w, color=PALETTE["teal"], label="Grievance Closure Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(g_merged["department"], rotation=22, ha="right")
    ax.set_title("Department-Wise Grievance Incidence vs. Grievance Closure Rate")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 96)
    ax.legend(loc="upper center", ncol=2)
    paths["08_grievance_closure_analysis"] = save_figure(fig, out_dir / "08_grievance_closure_analysis.png")

    # 9. Missing-value analysis (Before vs After Cleaning)
    piv_miss = missing_df.pivot(index="column", columns="stage", values="missing_pct").fillna(0.0)
    piv_miss = piv_miss.loc[piv_miss.max(axis=1) > 0].sort_values("Before Cleaning", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    piv_miss.plot(kind="barh", ax=ax, color=[PALETTE["teal"], PALETTE["coral"]])
    ax.set_title("Missing-Value Analysis: Before vs. After Preprocessing")
    ax.set_xlabel("Missing Values (%)")
    ax.set_ylabel("Dataset Column")
    ax.legend(title="Pipeline Stage")
    paths["09_missing_value_analysis"] = save_figure(fig, out_dir / "09_missing_value_analysis.png")

    # 10. Outlier analysis (Raw vs Winsorized TAT Boxplots by Department)
    sample_tat = clean_df.loc[clean_df["turnaround_time_raw"].notna(), ["department", "turnaround_time_raw", "turnaround_time_clean"]].sample(
        n=min(60_000, len(clean_df)), random_state=42
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    sns.boxplot(data=sample_tat, y="department", x="turnaround_time_raw", ax=axes[0], color=PALETTE["coral"], fliersize=1.5)
    axes[0].set_title("Raw Valid Turnaround Time (With Backlog Outliers)")
    axes[0].set_xlabel("Turnaround Time (Days)")
    axes[0].set_ylabel("Department")
    sns.boxplot(data=sample_tat, y="department", x="turnaround_time_clean", ax=axes[1], color=PALETTE["teal"], fliersize=1.5)
    axes[1].set_title("Winsorized Turnaround Time (99th Percentile Cap)")
    axes[1].set_xlabel("Turnaround Time Clean (Days)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    paths["10_outlier_analysis"] = save_figure(fig, out_dir / "10_outlier_analysis.png")

    # 11. Correlation heatmap (Entity-level behavioral features)
    corr_cols = [
        "frequency",
        "operational_value",
        "mean_recency_days",
        "request_growth_rate",
        "seasonal_demand_cv",
        "avg_turnaround_time",
        "tat_to_sla_ratio",
        "sla_breach_rate",
        "grievance_rate",
        "grievance_closure_rate",
        "pending_request_rate",
        "service_completion_rate",
        "digital_channel_share",
    ]
    corr_mat = entity_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation Heatmap of Entity-Level Behavioral Features (n=594)")
    plt.tight_layout()
    paths["11_correlation_heatmap"] = save_figure(fig, out_dir / "11_correlation_heatmap.png")

    # 12. Turnaround time distribution (raw skewed vs log1p transformed)
    tat_vals = clean_df["turnaround_time_clean"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].hist(tat_vals, bins=50, color=PALETTE["navy"], edgecolor="white", alpha=0.88)
    axes[0].set_title(f"Turnaround Time Distribution (Skewness = {tat_vals.skew():.2f})")
    axes[0].set_xlabel("Turnaround Time Clean (Days)")
    axes[0].set_ylabel("Request Count")
    log_tat = np.log1p(tat_vals)
    axes[1].hist(log_tat, bins=45, color=PALETTE["teal"], edgecolor="white", alpha=0.88)
    axes[1].set_title(f"Log-Transformed log1p(TAT) Distribution (Skewness = {log_tat.skew():.2f})")
    axes[1].set_xlabel("log(1 + Turnaround Time)")
    axes[1].set_ylabel("Request Count")
    plt.tight_layout()
    paths["12_turnaround_time_distribution"] = save_figure(fig, out_dir / "12_turnaround_time_distribution.png")

    # 13. Service category performance comparison (TAT-to-SLA vs SLA Breach vs Volume)
    srv_perf = (
        entity_df.groupby("service_type", as_index=False)
        .agg(
            total_requests=("frequency", "sum"),
            mean_tat_sla=("tat_to_sla_ratio", "mean"),
            sla_breach_pct=("sla_breach_rate", lambda s: s.mean() * 100),
            grievance_pct=("grievance_rate", lambda s: s.mean() * 100),
        )
        .sort_values("sla_breach_pct")
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    scatter = ax.scatter(
        srv_perf["mean_tat_sla"],
        srv_perf["sla_breach_pct"],
        s=srv_perf["total_requests"] / 65,
        c=srv_perf["grievance_pct"],
        cmap="YlOrRd",
        alpha=0.85,
        edgecolors=PALETTE["navy"],
        linewidth=1.0,
    )
    # Deterministic staggered annotation offsets to prevent overlap or axis clipping
    offsets = [
        (10, -10), (-115, 18), (12, -14), (10, 8), (-135, 6),
        (12, -10), (-130, 4), (12, 8), (-125, -18), (14, 12),
        (-135, 10), (12, -6), (-125, 10), (10, -8), (-145, 10),
        (-135, -14), (-140, 8), (-165, -12),
    ]
    for i, row in srv_perf.iterrows():
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(
            row["service_type"],
            (row["mean_tat_sla"], row["sla_breach_pct"]),
            fontsize=7.6,
            xytext=(dx, dy),
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
        )
    ax.axvline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    ax.set_xlim(0.55, 1.38)
    ax.set_ylim(14, 65)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Grievance Rate (%)")
    ax.set_title("Service Performance Matrix: TAT-to-SLA Ratio vs. SLA Breach Rate (Bubble = Volume)")
    ax.set_xlabel("Mean Turnaround-to-SLA Ratio")
    ax.set_ylabel("SLA Breach Rate (%)")
    paths["13_service_performance_comparison"] = save_figure(fig, out_dir / "13_service_performance_comparison.png")

    return paths
