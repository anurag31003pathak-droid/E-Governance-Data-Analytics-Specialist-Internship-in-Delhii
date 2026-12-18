"""Phase 11: Interactive Streamlit + Plotly E-Governance Analytics Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path

st.set_page_config(
    page_title="Citizen Service Segmentation | DMC IT Cell",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = ["#1B365D", "#008080", "#E09F3E", "#D1495B", "#2B7BBA", "#6A4C93"]


@st.cache_data(show_spinner="Loading analytical datasets...")
def load_dashboard_data() -> dict:
    cfg = load_config()
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])

    req_cols = [
        "request_id",
        "service_type",
        "department",
        "office_code",
        "district",
        "request_date",
        "request_month",
        "period_label",
        "service_status",
        "application_channel",
        "turnaround_time_clean",
        "sla_days",
        "sla_breached",
        "grievance_flag",
        "grievance_closed",
        "service_priority",
    ]
    req_df = pd.read_parquet(resolve_path(cfg["data"]["clean_path"]), columns=req_cols)
    seg_df = pd.read_parquet(resolve_path("data/processed/entity_segmented_final.parquet"))
    mig_df = pd.read_parquet(resolve_path("data/processed/entity_migration_results.parquet"))

    # Attach entity segment to request_df for seamless Segment filtering across all sections
    seg_lookup = seg_df[["office_code", "service_type", "kmeans_segment", "rfm_segment"]]
    req_df = req_df.merge(seg_lookup, on=["office_code", "service_type"], how="left")

    return {
        "req_df": req_df,
        "seg_df": seg_df,
        "mig_df": mig_df,
        "rfm_sum": pd.read_csv(tables_dir / "rfm_segment_summary.csv"),
        "k_eval": pd.read_csv(tables_dir / "kmeans_k_evaluation.csv"),
        "feat_sel": pd.read_csv(tables_dir / "kmeans_feature_selection.csv"),
        "profiles": pd.read_csv(tables_dir / "final_segment_profiles.csv"),
        "recs": pd.read_csv(tables_dir / "business_recommendations.csv"),
        "mig_matrix": pd.read_csv(tables_dir / "segment_migration_matrix.csv", index_col=0),
        "stab_summary": pd.read_csv(tables_dir / "stability_overall_summary.csv"),
        "stab_per_seg": pd.read_csv(tables_dir / "stability_per_segment.csv"),
        "model_comp": pd.read_csv(tables_dir / "model_comparison_summary.csv"),
    }


def main() -> None:
    data = load_dashboard_data()
    req_df = data["req_df"]
    seg_df = data["seg_df"]
    mig_df = data["mig_df"]

    st.title("Citizen Service Segmentation & E-Governance Analytics")
    st.caption(
        "Simulated Delhi Municipal Corporation IT Cell | Synthetic Demonstration Dataset (800,000 raw / 786,031 cleaned requests, 2024–2025)"
    )

    # ------------------------------------------------------------------
    # Sidebar Filters (6 required dimensions)
    # ------------------------------------------------------------------
    st.sidebar.header("Analytical Filters")
    period_opts = ["All (2024–2025)", "Period 1 (2024)", "Period 2 (2025)"]
    sel_period = st.sidebar.selectbox("Time Period", period_opts, index=0)

    sel_districts = st.sidebar.multiselect(
        "District", sorted(req_df["district"].unique().tolist()), default=[]
    )
    sel_depts = st.sidebar.multiselect(
        "Department", sorted(req_df["department"].unique().tolist()), default=[]
    )
    avail_services = (
        sorted(req_df.loc[req_df["department"].isin(sel_depts), "service_type"].unique().tolist())
        if sel_depts
        else sorted(req_df["service_type"].unique().tolist())
    )
    sel_services = st.sidebar.multiselect("Service Type", avail_services, default=[])

    avail_offices = (
        sorted(req_df.loc[req_df["district"].isin(sel_districts), "office_code"].unique().tolist())
        if sel_districts
        else sorted(req_df["office_code"].unique().tolist())
    )
    sel_offices = st.sidebar.multiselect("Office Code", avail_offices, default=[])

    sel_segments = st.sidebar.multiselect(
        "Final Segment (K-Means)", sorted(seg_df["kmeans_segment"].unique().tolist()), default=[]
    )

    # Filter request-level dataframe
    f_req = req_df
    f_seg = seg_df
    f_mig = mig_df

    if sel_period != "All (2024–2025)":
        f_req = f_req.loc[f_req["period_label"] == sel_period]
    if sel_districts:
        f_req = f_req.loc[f_req["district"].isin(sel_districts)]
        f_seg = f_seg.loc[f_seg["district"].isin(sel_districts)]
        f_mig = f_mig.loc[f_mig["district"].isin(sel_districts)]
    if sel_depts:
        f_req = f_req.loc[f_req["department"].isin(sel_depts)]
        f_seg = f_seg.loc[f_seg["department"].isin(sel_depts)]
        f_mig = f_mig.loc[f_mig["department"].isin(sel_depts)]
    if sel_services:
        f_req = f_req.loc[f_req["service_type"].isin(sel_services)]
        f_seg = f_seg.loc[f_seg["service_type"].isin(sel_services)]
        f_mig = f_mig.loc[f_mig["service_type"].isin(sel_services)]
    if sel_offices:
        f_req = f_req.loc[f_req["office_code"].isin(sel_offices)]
        f_seg = f_seg.loc[f_seg["office_code"].isin(sel_offices)]
        f_mig = f_mig.loc[f_mig["office_code"].isin(sel_offices)]
    if sel_segments:
        f_req = f_req.loc[f_req["kmeans_segment"].isin(sel_segments)]
        f_seg = f_seg.loc[f_seg["kmeans_segment"].isin(sel_segments)]
        f_mig = f_mig.loc[f_mig["kmeans_seg_p1"].isin(sel_segments) | f_mig["kmeans_seg_p2"].isin(sel_segments)]

    # ------------------------------------------------------------------
    # Top KPI Cards (7 required KPIs; guard empty/missing denominators as "N/A")
    # ------------------------------------------------------------------
    total_req = len(f_req)
    completed_req = int((f_req["service_status"] == "Closed").sum())
    pending_req = int(f_req["service_status"].isin(["Open", "Pending"]).sum())

    tat_valid = f_req["turnaround_time_clean"].dropna()
    avg_tat_str = f"{float(tat_valid.mean()):.1f}" if len(tat_valid) > 0 else "N/A"

    sla_valid = f_req["sla_breached"].dropna()
    sla_breach_str = f"{float(sla_valid.mean() * 100.0):.1f}%" if len(sla_valid) > 0 else "N/A"

    g_sub = f_req.loc[f_req["grievance_flag"] == 1, "grievance_closed"].dropna()
    g_close_str = f"{float(g_sub.mean() * 100.0):.1f}%" if len(g_sub) > 0 else "N/A"
    n_segments = int(f_seg["kmeans_segment"].nunique()) if not f_seg.empty else 0

    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("Total Requests", f"{total_req:,}")
    k2.metric("Completed", f"{completed_req:,}")
    k3.metric("Open / Pending", f"{pending_req:,}")
    k4.metric("Avg TAT (Days)", avg_tat_str)
    k5.metric("SLA Breach Rate", sla_breach_str)
    k6.metric("Grievance Closure", g_close_str)
    k7.metric("Active Segments", f"{n_segments}")

    if f_req.empty:
        st.warning("No citizen service requests match the active filter combination. Broaden your sidebar selections.")
        return

    st.divider()

    # ------------------------------------------------------------------
    # Navigation Tabs covering all 12 required dashboard sections
    # ------------------------------------------------------------------
    tabs = st.tabs(
        [
            "1. Executive Overview & Demand",
            "2. District, Dept & Office",
            "3. TAT, SLA & Grievances",
            "4. RFM & K-Means Models",
            "5. Segment Profiles & Migration",
            "6. Recommendations",
        ]
    )

    # TAB 1: Executive Overview + Service Demand Analysis
    with tabs[0]:
        st.subheader("1. Executive Overview & 2. Service Demand Analysis")
        col1, col2 = st.columns(2)
        with col1:
            monthly = (
                f_req.groupby("request_month", as_index=False)
                .agg(requests=("request_id", "count"), sla_breach=("sla_breached", "mean"))
                .sort_values("request_month")
            )
            fig_m = px.line(
                monthly,
                x="request_month",
                y="requests",
                markers=True,
                title="Monthly Citizen Service Demand Trend",
                labels={"request_month": "Month", "requests": "Requests"},
                color_discrete_sequence=[PALETTE[0]],
            )
            st.plotly_chart(fig_m, use_container_width=True)
        with col2:
            srv_vol = (
                f_req.groupby(["service_type", "department"], as_index=False)["request_id"]
                .count()
                .rename(columns={"request_id": "requests"})
                .sort_values("requests", ascending=True)
            )
            fig_s = px.bar(
                srv_vol,
                x="requests",
                y="service_type",
                color="department",
                orientation="h",
                title="Service Demand Volume by Service Type & Department",
                color_discrete_sequence=PALETTE,
            )
            st.plotly_chart(fig_s, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            stat_df = f_req["service_status"].value_counts().reset_index()
            stat_df.columns = ["service_status", "count"]
            fig_st = px.pie(
                stat_df,
                names="service_status",
                values="count",
                hole=0.45,
                title="Application Status Breakdown",
                color_discrete_sequence=PALETTE,
            )
            st.plotly_chart(fig_st, use_container_width=True)
        with c4:
            ch_df = f_req["application_channel"].value_counts().reset_index()
            ch_df.columns = ["application_channel", "count"]
            fig_ch = px.bar(
                ch_df,
                x="application_channel",
                y="count",
                color="application_channel",
                title="Intake Channel Mix",
                color_discrete_sequence=PALETTE,
            )
            st.plotly_chart(fig_ch, use_container_width=True)

    # TAB 2: District, Department & Office Performance
    with tabs[1]:
        st.subheader("3. District Performance, 4. Department Performance & 5. Office Performance")
        d_agg = (
            f_req.groupby("district", as_index=False)
            .agg(
                requests=("request_id", "count"),
                avg_tat=("turnaround_time_clean", "mean"),
                sla_breach_pct=("sla_breached", lambda s: s.mean() * 100),
            )
            .sort_values("sla_breach_pct", ascending=False)
        )
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                px.bar(
                    d_agg,
                    x="district",
                    y="sla_breach_pct",
                    color="requests",
                    title="District SLA Breach Rate (%) & Volume",
                    labels={"sla_breach_pct": "SLA Breach (%)"},
                    color_continuous_scale="Tealrose",
                ),
                use_container_width=True,
            )
        with col2:
            dept_agg = (
                f_req.groupby("department", as_index=False)
                .agg(
                    requests=("request_id", "count"),
                    avg_tat=("turnaround_time_clean", "mean"),
                    grievance_pct=("grievance_flag", lambda s: s.mean() * 100),
                )
            )
            st.plotly_chart(
                px.scatter(
                    dept_agg,
                    x="avg_tat",
                    y="grievance_pct",
                    size="requests",
                    color="department",
                    title="Department Performance: Avg TAT vs. Grievance Rate",
                    labels={"avg_tat": "Avg Turnaround Time (Days)", "grievance_pct": "Grievance Rate (%)"},
                    color_discrete_sequence=PALETTE,
                ),
                use_container_width=True,
            )

        off_agg = (
            f_seg.groupby(["office_code", "district"], as_index=False)
            .agg(
                requests=("frequency", "sum"),
                tat_to_sla=("tat_to_sla_ratio", "mean"),
                sla_breach_pct=("sla_breach_rate", lambda s: s.mean() * 100),
                digital_pct=("digital_channel_share", lambda s: s.mean() * 100),
            )
            .sort_values("tat_to_sla", ascending=False)
        )
        st.plotly_chart(
            px.bar(
                off_agg,
                x="office_code",
                y="tat_to_sla",
                color="sla_breach_pct",
                hover_data=["district", "requests", "digital_pct"],
                title="Office-Wise Turnaround-to-SLA Ratio Across Filtered Zonal Offices",
                labels={"tat_to_sla": "Mean TAT / SLA Ratio", "sla_breach_pct": "SLA Breach %"},
                color_continuous_scale="RdYlGn_r",
            ),
            use_container_width=True,
        )

    # TAB 3: Turnaround Time + SLA & Grievance Analysis
    with tabs[2]:
        st.subheader("6. Turnaround Time Analysis & 7. SLA and Grievance Analysis")
        col1, col2 = st.columns(2)
        with col1:
            tat_nonnull = f_req.loc[f_req["turnaround_time_clean"].notna(), ["department", "turnaround_time_clean"]]
            if not tat_nonnull.empty:
                tat_sample = tat_nonnull.sample(n=min(30_000, len(tat_nonnull)), random_state=42)
                st.plotly_chart(
                    px.box(
                        tat_sample,
                        x="turnaround_time_clean",
                        y="department",
                        color="department",
                        title="Winsorized Turnaround Time Distribution by Department",
                        labels={"turnaround_time_clean": "Turnaround Time (Days)"},
                        color_discrete_sequence=PALETTE,
                    ),
                    use_container_width=True,
                )
            else:
                st.info("No resolved turnaround time records available under current filters.")
        with col2:
            g_srv = (
                f_req.groupby("service_type", as_index=False)
                .agg(
                    sla_breach_pct=("sla_breached", lambda s: s.mean() * 100),
                    grievance_pct=("grievance_flag", lambda s: s.mean() * 100),
                    requests=("request_id", "count"),
                )
            )
            st.plotly_chart(
                px.scatter(
                    g_srv,
                    x="sla_breach_pct",
                    y="grievance_pct",
                    size="requests",
                    text="service_type",
                    title="Service-Level SLA Breach (%) vs. Grievance Rate (%)",
                    labels={"sla_breach_pct": "SLA Breach (%)", "grievance_pct": "Grievance Rate (%)"},
                ),
                use_container_width=True,
            )

    # TAB 4: RFM Segmentation + K-Means Clustering
    with tabs[3]:
        st.subheader("8. RFM Segmentation & 9. K-Means Clustering")
        c1, c2 = st.columns(2)
        with c1:
            rfm_counts = f_seg["rfm_segment"].value_counts().reset_index()
            rfm_counts.columns = ["rfm_segment", "entities"]
            st.plotly_chart(
                px.bar(
                    rfm_counts,
                    x="entities",
                    y="rfm_segment",
                    orientation="h",
                    color="rfm_segment",
                    title="RFM-Style Segment Distribution (Filtered Entities)",
                    color_discrete_sequence=PALETTE,
                ),
                use_container_width=True,
            )
        with c2:
            fig_pca = px.scatter(
                f_seg,
                x="pca_1",
                y="pca_2",
                color="kmeans_segment",
                size="frequency",
                hover_data=["office_code", "district", "service_type", "sla_breach_rate", "grievance_rate"],
                title="K-Means Behavioral Clusters in 2D PCA Space",
                color_discrete_sequence=PALETTE,
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        st.markdown("#### Elbow & Silhouette Model Selection Metrics + RFM Comparison")
        m1, m2 = st.columns(2)
        with m1:
            k_eval = data["k_eval"]
            fig_k = go.Figure()
            fig_k.add_trace(go.Scatter(x=k_eval["k"], y=k_eval["inertia"], name="Inertia (WCSS)", mode="lines+markers"))
            fig_k.add_trace(go.Scatter(x=k_eval["k"], y=k_eval["silhouette_score"], name="Silhouette", yaxis="y2", mode="lines+markers"))
            fig_k.update_layout(
                title="Elbow Inertia & Silhouette Score Across Candidate k",
                xaxis_title="k",
                yaxis_title="Inertia",
                yaxis2=dict(title="Silhouette Score", overlaying="y", side="right"),
            )
            st.plotly_chart(fig_k, use_container_width=True)
        with m2:
            st.dataframe(data["model_comp"], use_container_width=True)
            st.dataframe(data["feat_sel"], use_container_width=True)

    # TAB 5: Segment Profiles + Segment Migration
    with tabs[4]:
        st.subheader("10. Segment Profiles & 11. Segment Migration (2024 → 2025)")
        if not f_req.empty:
            filt_prof = (
                f_req.groupby("kmeans_segment", as_index=False)
                .agg(
                    filtered_requests=("request_id", "count"),
                    avg_tat_days=("turnaround_time_clean", "mean"),
                    sla_breach_rate=("sla_breached", "mean"),
                    pending_rate=("service_status", lambda s: float(s.isin(["Open", "Pending"]).mean())),
                    grievance_rate=("grievance_flag", "mean"),
                )
                .sort_values("filtered_requests", ascending=False)
            )
            st.markdown("#### Filtered Segment Summary (Updates Live with Sidebar Filters)")
            st.dataframe(filt_prof.round(4), use_container_width=True)
        st.markdown("#### Global Entity-Level Final Segment Profiles (All 594 Delivery Units)")
        st.dataframe(data["profiles"], use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Cross-Period Stability Summary")
            st.dataframe(data["stab_summary"], use_container_width=True)
            st.dataframe(data["stab_per_seg"], use_container_width=True)
        with c2:
            # Interactive Plotly Sankey from filtered migration dataframe
            mig_ct = pd.crosstab(f_mig["kmeans_seg_p1"], f_mig["kmeans_seg_p2"])
            if not mig_ct.empty:
                p1_nodes = [f"2024: {s}" for s in mig_ct.index]
                p2_nodes = [f"2025: {s}" for s in mig_ct.columns]
                all_nodes = p1_nodes + p2_nodes
                sources, targets, values = [], [], []
                for i, s1 in enumerate(mig_ct.index):
                    for j, s2 in enumerate(mig_ct.columns):
                        v = int(mig_ct.loc[s1, s2])
                        if v > 0:
                            sources.append(i)
                            targets.append(len(p1_nodes) + j)
                            values.append(v)
                fig_sankey = go.Figure(
                    go.Sankey(
                        node=dict(label=all_nodes, pad=18, thickness=20, color=PALETTE[: len(p1_nodes)] * 2),
                        link=dict(source=sources, target=targets, value=values),
                    )
                )
                fig_sankey.update_layout(title_text="Interactive Segment Migration Sankey (2024 → 2025)")
                st.plotly_chart(fig_sankey, use_container_width=True)

    # TAB 6: Business Recommendations
    with tabs[5]:
        st.subheader("12. Segment-Wise Business Recommendations")
        st.info(
            "Note: Cost bands reflect relative planning assumptions (not measured financial expenditures); targets represent measurable 6–9 month operational KPI goals."
        )
        for _, row in data["recs"].iterrows():
            with st.expander(f"📌 {row['segment_name']} — {row['recommended_action']}", expanded=True):
                c1, c2 = st.columns(2)
                c1.markdown(f"**Existing Problem:** {row['existing_problem']}")
                c1.markdown(f"**Implementation Strategy:** {row['implementation_strategy']}")
                c1.markdown(f"**Cost Band (Assumption):** {row['estimated_implementation_cost']}")
                c2.markdown(f"**Expected Operational Benefit:** {row['expected_operational_benefit']}")
                c2.markdown(f"**Measurable KPI:** {row['measurable_kpi']}")
                c2.markdown(f"**Target Improvement:** {row['target_improvement']}")
                c2.markdown(f"**Timeline:** {row['implementation_timeline']}")


if __name__ == "__main__":
    main()
