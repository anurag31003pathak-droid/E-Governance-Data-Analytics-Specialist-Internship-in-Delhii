"""Phase 12: Generate formal academic & business Word report (docs/project_report.docx)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x00, 0x80, 0x80)
SLATE = RGBColor(0x47, 0x55, 0x69)


def _shade_cell(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_heading(text, level=1)
    for r in p.runs:
        r.font.color.rgb = NAVY
        r.font.size = Pt(15)
        r.font.bold = True


def _add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_heading(text, level=2)
    for r in p.runs:
        r.font.color.rgb = TEAL
        r.font.size = Pt(12)
        r.font.bold = True


def _add_df_table(doc: Document, df: pd.DataFrame, max_rows: int = 20, col_widths: List[float] | None = None) -> None:
    sub = df.head(max_rows).copy()
    table = doc.add_table(rows=len(sub) + 1, cols=len(sub.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, col in enumerate(sub.columns):
        cell = table.rows[0].cells[j]
        _shade_cell(cell, "1B365D")
        p = cell.paragraphs[0]
        r = p.add_run(str(col).replace("_", " ").title())
        r.bold = True
        r.font.size = Pt(8.2)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, (_, row) in enumerate(sub.iterrows(), start=1):
        bg = "F8FAFC" if i % 2 == 0 else "FFFFFF"
        for j, col in enumerate(sub.columns):
            cell = table.rows[i].cells[j]
            _shade_cell(cell, bg)
            val = row[col]
            if isinstance(val, float):
                text = f"{val:,.4f}" if abs(val) < 1 else (f"{val:,.3f}" if abs(val) < 10 else f"{val:,.2f}")
            else:
                text = str(val)
            p = cell.paragraphs[0]
            r = p.add_run(text)
            r.font.size = Pt(8.0)
            if col_widths and j < len(col_widths):
                cell.width = Inches(col_widths[j])
    doc.add_paragraph()


def _add_chart(doc: Document, chart_path: Path, caption: str, width: float = 6.2) -> None:
    if chart_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(chart_path), width=Inches(width))
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cp.add_run(caption)
        cr.italic = True
        cr.font.size = Pt(9)
        cr.font.color.rgb = SLATE


def generate_word_report(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    charts_dir = resolve_path(cfg["outputs"]["charts_dir"])
    out_path = resolve_path(cfg["outputs"]["docs_dir"]) / "project_report.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(resolve_path(cfg["data"]["raw_path"]))
    clean_df = pd.read_parquet(resolve_path(cfg["data"]["clean_path"]))
    audit_df = pd.read_csv(tables_dir / "cleaning_audit_log.csv")
    ba_df = pd.read_csv(tables_dir / "data_quality_before_after.csv")
    dist_df = pd.read_csv(tables_dir / "eda_district_summary.csv")
    dept_df = pd.read_csv(tables_dir / "eda_department_summary.csv")
    feat_df = pd.read_csv(tables_dir / "feature_definitions.csv")
    rfm_df = pd.read_csv(tables_dir / "rfm_segment_summary.csv")
    screen_df = pd.read_csv(tables_dir / "kmeans_feature_selection.csv")
    keval_df = pd.read_csv(tables_dir / "kmeans_k_evaluation.csv")
    comp_df = pd.read_csv(tables_dir / "model_comparison_summary.csv")
    kpi_tests_df = pd.read_csv(tables_dir / "kpi_separation_tests.csv")
    prof_df = pd.read_csv(tables_dir / "final_segment_profiles.csv")
    recs_df = pd.read_csv(tables_dir / "business_recommendations.csv")
    stab_sum = pd.read_csv(tables_dir / "stability_overall_summary.csv")
    stab_seg = pd.read_csv(tables_dir / "stability_per_segment.csv")
    mig_mat = pd.read_csv(tables_dir / "segment_migration_matrix.csv")
    drivers_df = pd.read_csv(tables_dir / "migration_drivers.csv")

    total_raw = len(raw_df)
    total_clean = len(clean_df)
    closed_cnt = int((clean_df["service_status"] == "Closed").sum())
    pending_cnt = int(clean_df["service_status"].isin(["Open", "Pending"]).sum())
    rejected_cnt = int((clean_df["service_status"] == "Rejected").sum())
    cancelled_cnt = int((clean_df["service_status"] == "Cancelled").sum())
    avg_tat = float(clean_df["turnaround_time_clean"].mean())
    med_tat = float(clean_df["turnaround_time_clean"].median())
    sla_breach_pct = float(clean_df["sla_breached"].mean() * 100)
    sla_unknown_cnt = int(clean_df["sla_breached"].isna().sum())
    griev_rate_pct = float(clean_df["grievance_flag"].mean() * 100)
    griev_close_pct = float(clean_df.loc[clean_df["grievance_flag"] == 1, "grievance_closed"].mean() * 100)
    km_sil = float(comp_df.loc[comp_df["model"] == "K-Means Behavioral Clustering", "silhouette_in_feature_space"].iloc[0])
    rfm_sil = float(comp_df.loc[comp_df["model"] == "RFM-Style Rule Segmentation", "silhouette_in_feature_space"].iloc[0])
    km_ret = float(stab_sum.loc[stab_sum["model"] == "K-Means Behavioral Clustering", "retention_pct"].iloc[0])
    km_ret_n = int(stab_sum.loc[stab_sum["model"] == "K-Means Behavioral Clustering", "retained_entities"].iloc[0])
    km_mig_n = int(stab_sum.loc[stab_sum["model"] == "K-Means Behavioral Clustering", "migrated_entities"].iloc[0])
    rfm_ret = float(stab_sum.loc[stab_sum["model"] == "RFM-Style Rule Segmentation", "retention_pct"].iloc[0])
    sla_spread_km = float(comp_df.loc[comp_df["model"] == "K-Means Behavioral Clustering", "sla_breach_spread"].iloc[0] * 100)
    sla_spread_rfm = float(comp_df.loc[comp_df["model"] == "RFM-Style Rule Segmentation", "sla_breach_spread"].iloc[0] * 100)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # 1. COVER PAGE
    doc.add_paragraph("\n\n\n")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("CITIZEN SERVICE SEGMENTATION STUDY\n")
    r.bold = True
    r.font.size = Pt(24)
    r.font.color.rgb = NAVY

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("Data-Driven Strategies for Improving E-Governance Service Delivery")
    r2.italic = True
    r2.font.size = Pt(15)
    r2.font.color.rgb = TEAL

    doc.add_paragraph("\n")
    meta_p = doc.add_paragraph()
    meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_p.add_run(
        "Organization Context: Delhi Municipal Corporation IT Cell (Simulated)\n"
        "Internship Track: YuvaIntern – E-Governance Data Analytics Specialist\n"
        "Observation Window: January 2024 – December 2025 (24 Months)\n"
        "Dataset Basis: 800,000 Raw / 786,031 Cleaned Synthetic Citizen Service Requests\n"
        "Deliverable Type: Final Technical & Business Analytics Report"
    ).font.size = Pt(11)
    doc.add_page_break()

    # 2. EXECUTIVE SUMMARY
    _add_heading_1(doc, "2. Executive Summary")
    doc.add_paragraph(
        f"This study analyzes citizen service delivery for a simulated Delhi Municipal Corporation IT Cell using {total_clean:,} cleaned service requests "
        f"(processed from {total_raw:,} synthetic records spanning January 2024 to December 2025), covering 11 Delhi districts, 6 municipal departments, 18 service types, and 33 zonal offices. "
        f"System-wide operational metrics show a {sla_breach_pct:.2f}% SLA breach rate (computed over {total_clean - sla_unknown_cnt:,} requests with verifiable SLA status), "
        f"a {avg_tat:.2f}-day mean turnaround time (median {med_tat:.1f} days), {griev_rate_pct:.2f}% grievance incidence, and a {griev_close_pct:.2f}% grievance closure rate, with {pending_cnt:,} applications still open or pending."
    )
    doc.add_paragraph(
        f"To replace uniform administration with targeted operational governance, 18 behavioral features were engineered across 594 Office-Service Delivery Units. "
        f"Comparing deterministic 5-segment RFM scoring against unsupervised K-Means clustering (k=3) demonstrates that K-Means provides moderate but meaningful cluster compactness "
        f"(Silhouette {km_sil:.4f} vs. {rfm_sil:.4f} for RFM), strong operational KPI separation (all 10 tested KPIs significant after Holm-Bonferroni correction at p < 0.01; SLA breach spread {sla_spread_km:.2f} pp vs. {sla_spread_rfm:.2f} pp), "
        f"and {km_ret:.2f}% cross-period stability ({km_ret_n}/594 retained from 2024 to 2025 vs. {rfm_ret:.2f}% for RFM). "
        "Each final segment maps to a proposed operational intervention with relative cost bands and measurable 6–9 month KPI targets."
    )

    # 3. INTRODUCTION
    _add_heading_1(doc, "3. Introduction")
    doc.add_paragraph(
        "Municipal corporations manage diverse citizen interfaces ranging from 3-day sanitation complaints and 7-day birth/death certificates to 45-day building plan approvals. "
        "Treating every zonal office and service queue identically masks sharp performance gaps between digitized urban hubs and capacity-strained outer districts. "
        "Behavioral segmentation groups delivery units by demand volume, turnaround speed relative to SLA, pendency, grievance friction, and intake channels so leadership can tailor operational interventions."
    )

    # 4. PROBLEM STATEMENT
    _add_heading_1(doc, "4. Problem Statement")
    doc.add_paragraph(
        "Management at the simulated Delhi Municipal Corporation IT Cell currently distributes staff capacity, SLA alerts, and digitization investments uniformly across districts and departments. "
        "Leadership suspects misallocated effort on low-friction queues, overlooked capacity strain in high-growth outer districts, concentrated pendency in Town Planning and Engineering queues, and uneven grievance resolution across counter-heavy offices."
    )

    # 5. PROJECT OBJECTIVES
    _add_heading_1(doc, "5. Project Objectives")
    for obj in [
        "Investigate open Indian government data portals and construct a documented, reproducible 800,000-record synthetic dataset where granular request logs are restricted.",
        "Execute an auditable preprocessing pipeline resolving duplicates, mixed date formats, legacy office codes, status variants, negative turnaround anomalies, and extreme outliers.",
        "Engineer entity-level RFM and operational behavioral features at the (office_code, service_type) grain (n = 594).",
        "Perform comprehensive Exploratory Data Analysis across districts, departments, offices, monthly trends, seasonality, SLAs, and grievances.",
        "Implement and compare deterministic RFM-style segmentation against K-Means clustering using Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz, and Holm-Bonferroni corrected KPI tests.",
        "Profile all final segments, formulate actionable business recommendations (clearly separating measured/simulated findings from planning assumptions), and evaluate 2024 vs. 2025 stability.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # 6. DATASET DESCRIPTION
    _add_heading_1(doc, "6. Dataset Description")
    doc.add_paragraph(
        f"Disclosure: All {total_raw:,} records are synthetically generated (random_seed = 42) for analytical demonstration and must not be represented as official Delhi Municipal Corporation operational logs. "
        f"The raw dataset comprises {total_raw:,} rows and {raw_df.shape[1]} columns spanning 2024-01-01 to 2025-12-31 across 11 Delhi districts, 6 departments, 18 service types, 33 canonical zonal offices (plus 5 legacy pre-July 2024 codes), and 4 intake channels."
    )

    # 7. DATA COLLECTION METHODOLOGY
    _add_heading_1(doc, "7. Data Collection Methodology")
    doc.add_paragraph(
        "Prior to simulation, public e-Governance sources—including Open Government Data Platform India (data.gov.in), Delhi e-District statistics, MCD/NDMC portals, and DARPG CPGRAMS monthly reports—were reviewed. "
        "Because individual citizen service logs contain personally identifiable information (PII) and are restricted to internal government dashboards, only macro aggregates are publicly downloadable. "
        "A deterministic NumPy/Pandas generator was therefore built to simulate realistic district demand weights, fiscal/monsoon seasonality, office-tier efficiency disparities, 2025 capacity/digitization shifts, and real-world log defects."
    )

    # 8. DATA CLEANING AND PREPROCESSING
    _add_heading_1(doc, "8. Data Cleaning and Preprocessing")
    doc.add_paragraph(
        f"An 8-step preprocessing pipeline reconciled all {total_raw:,} raw rows into {total_clean:,} valid records, 12,000 exact duplicate removals, and 1,969 quarantined invalid/out-of-window records (786,031 + 12,000 + 1,969 = 800,000). "
        "Applications without a closure_date were never automatically classified as Closed: Open and Pending records keep NaT closure dates and NaN turnaround times, while 6,804 Closed records with missing/invalid closure dates were flagged (`closure_missing_anomaly`) and excluded from SLA breach denominators (`sla_breached = NaN` across 7,140 unresolved-date resolved rows) rather than fabricating breach status. "
        "Extreme right-tail turnaround outliers were winsorized per service type at the 99th percentile (`turnaround_time_clean`) while retaining raw values (`turnaround_time_raw`)."
    )
    _add_heading_2(doc, "8.1 Cleaning Audit Log & Quality Comparison")
    _add_df_table(doc, audit_df[["step_order", "operation", "rows_before", "rows_affected", "rows_after"]])
    _add_df_table(doc, ba_df)
    _add_chart(doc, charts_dir / "09_missing_value_analysis.png", "Figure 1: Missing-Value Analysis Before vs. After Preprocessing")

    # 9. EXPLORATORY DATA ANALYSIS
    _add_heading_1(doc, "9. Exploratory Data Analysis")
    doc.add_paragraph(
        f"Across {total_clean:,} cleaned requests, {closed_cnt:,} (78.15%) were Closed, {pending_cnt:,} (11.12%) remained Open or Pending, {rejected_cnt:,} (6.70%) were Rejected, and {cancelled_cnt:,} (4.03%) were Cancelled. "
        f"Turnaround time is strongly right-skewed (mean {avg_tat:.2f} days vs. median {med_tat:.1f} days). Geographic and service bottlenecks concentrate in North East Delhi (44.56% SLA breach), Shahdara (43.07%), and Town Planning/Engineering services (Encroachment & Demolition 59.16%, Road Pothole 51.76%). "
        "Note that the December 2025 drop in Closed counts reflects natural right-censoring at the 2025-12-31 observation cutoff."
    )
    _add_df_table(doc, dist_df.round(4))
    _add_df_table(doc, dept_df.round(4))
    _add_chart(doc, charts_dir / "02_district_request_distribution.png", "Figure 2: District-Wise Service Request Volume & SLA Breach Rate")
    _add_chart(doc, charts_dir / "05_monthly_request_trends.png", "Figure 3: Monthly Citizen Service Request Volume Trend (2024–2025)")
    _add_chart(doc, charts_dir / "12_turnaround_time_distribution.png", "Figure 4: Right-Skewed Turnaround Time vs. Log-Transformed Distribution")
    _add_chart(doc, charts_dir / "13_service_performance_comparison.png", "Figure 5: Service Performance Matrix (TAT-to-SLA Ratio vs. SLA Breach Rate)")

    # 10. FEATURE ENGINEERING
    _add_heading_1(doc, "10. Feature Engineering")
    doc.add_paragraph(
        "Behavioral features were aggregated at the `(office_code, service_type)` grain (594 delivery units), balancing operational actionability with robust sample sizes (~1,323 requests/unit mean). "
        "Because municipal service logs do not contain fee revenue, `operational_value` is defined explicitly as a non-monetary priority-weighted volume proxy: sum(service_value_weight). "
        "To ensure strict mathematical consistency across the 24-month window and 12-month stability windows, `request_growth_rate` is computed uniformly as the annualized monthly OLS trend slope normalized by mean monthly volume (while `yoy_growth_rate` is also tracked on the full 24-month dataset)."
    )
    _add_df_table(doc, feat_df, max_rows=20)
    _add_chart(doc, charts_dir / "11_correlation_heatmap.png", "Figure 6: Correlation Heatmap of Entity-Level Behavioral Features")

    # 11. RFM METHODOLOGY
    _add_heading_1(doc, "11. RFM Methodology")
    doc.add_paragraph(
        "Quintile scores (1–5) were computed for Recency (`mean_recency_days`, inverted so fresher demand scores 5, chosen because latest-request `recency_days` saturates at 0 days for >75% of daily active queues), Frequency, and Operational Value. "
        "Deterministic rule thresholds assigned all 594 entities into 5 demand-tier segments, each exceeding 6% of the entity base."
    )
    _add_df_table(doc, rfm_df[["rfm_segment", "entity_count", "entity_pct", "volume_pct", "avg_tat_days", "sla_breach_rate", "grievance_rate"]].round(4))
    _add_chart(doc, charts_dir / "14_rfm_segmentation_overview.png", "Figure 7: RFM Segment Distribution and R/F/V Score Profiles")

    # 12. K-MEANS METHODOLOGY
    _add_heading_1(doc, "12. K-Means Methodology")
    doc.add_paragraph(
        "Twelve candidate behavioral features were screened for right-skewness (`log1p` applied to `frequency`, `operational_value`, `tat_to_sla_ratio`, `pending_request_rate`, `service_completion_rate`, and `grievance_rate`) and multicollinearity (`|r| >= 0.85`). "
        "Six orthogonal inputs survived screening—`frequency`, `request_growth_rate`, `seasonal_demand_cv`, `sla_breach_rate`, `grievance_rate`, and `digital_channel_share`—and were standardized using `StandardScaler` (`random_state = 42`, `n_init = 20`)."
    )
    _add_df_table(doc, screen_df)

    # 13. OPTIMAL CLUSTER SELECTION
    _add_heading_1(doc, "13. Optimal Cluster Selection")
    _add_df_table(doc, keval_df)
    doc.add_paragraph(
        "Evaluating k = 2..8, k = 3 was selected among k >= 3 meeting the >= 5% minimum cluster size constraint: k = 3 achieved the highest Silhouette Score (0.2311), highest Calinski-Harabasz Index (194.76), and largest Elbow curvature gain drop (160.98), with minimum segment share of 26.26% (156 entities). "
        "Honest Assessment: A Silhouette Score of 0.2311 indicates moderate, realistic behavioral separation in continuous operational space rather than sharply isolated synthetic blobs."
    )
    _add_chart(doc, charts_dir / "15_kmeans_elbow_silhouette.png", "Figure 8: K-Means Elbow Curve and Silhouette Score Evaluation")
    _add_chart(doc, charts_dir / "16_kmeans_pca_clusters.png", "Figure 9: Final K-Means Clusters (k=3) in 2D PCA Space")

    # 14. MODEL COMPARISON
    _add_heading_1(doc, "14. Model Comparison")
    _add_df_table(doc, comp_df)
    _add_df_table(doc, kpi_tests_df.loc[kpi_tests_df["approach"] == "kmeans_segment", ["kpi", "anova_f", "eta_squared", "kruskal_h", "epsilon_squared", "anova_p_holm", "significant_p01"]])
    doc.add_paragraph(
        f"Methodological Caveat & Selection Justification: Because K-Means optimizes compactness directly in the 6-feature behavioral space, its higher Silhouette ({km_sil:.4f} vs. {rfm_sil:.4f} for RFM) is expected under that objective. "
        f"To compare both methods fairly, we evaluate external operational KPI differentiation, effect sizes, and cross-period stability: K-Means produces much larger effect sizes on SLA breach (eta^2 = 0.6748; spread {sla_spread_km:.2f} pp vs. {sla_spread_rfm:.2f} pp) and digital channel adoption (eta^2 = 0.6060), "
        f"passes Holm-Bonferroni corrected significance across all 10 KPIs (p < 0.01), and achieves higher year-over-year stability ({km_ret:.2f}% vs. {rfm_ret:.2f}%). K-Means is selected as the primary operational model, while RFM remains useful as a complementary demand-volume overlay."
    )

    # 15. FINAL SEGMENTATION RESULTS
    _add_heading_1(doc, "15. Final Segmentation Results")
    doc.add_paragraph(
        "The final k = 3 K-Means model classifies all 594 Office-Service Delivery Units into three balanced, behaviorally distinct segments: "
        "High-Volume Digital Performers (272 units, 45.79% of units, 58.02% of requests), "
        "Surging SLA-Strained Queues (166 units, 27.95% of units, 25.22% of requests), and "
        "Counter-Reliant Moderate Queues (156 units, 26.26% of units, 16.76% of requests)."
    )

    # 16. SEGMENT PROFILES
    _add_heading_1(doc, "16. Segment Profiles")
    doc.add_paragraph(
        "All segment rates and mean turnaround times below are computed using exact segment-level request denominators (`sum(breached) / sum(eligible)`, `sum(tat) / sum(valid_tat)`, `sum(grievances) / sum(requests)`) so segment totals reconcile exactly to the 786,031 cleaned requests."
    )
    _add_df_table(
        doc,
        prof_df[
            [
                "segment_id", "segment_name", "entity_count", "pct_total_entities",
                "service_request_volume", "pct_total_volume", "avg_turnaround_time",
                "sla_breach_rate", "pending_application_rate", "grievance_rate",
                "grievance_closure_rate", "digital_channel_share", "growth_rate",
            ]
        ].round(4),
    )
    _add_chart(doc, charts_dir / "17_segment_kpi_profiles.png", "Figure 10: Operational KPI Comparison Across Final Behavioral Segments")

    # 17. BUSINESS RECOMMENDATIONS
    _add_heading_1(doc, "17. Business Recommendations")
    doc.add_paragraph(
        "Important Distinction: The recommendations below represent proposed future interventions derived from segment profiles—none (including proposed DigiLocker API integration or dynamic queue pooling) have been implemented in production. "
        "Cost bands reflect planning assumptions rather than audited municipal budgets, and target improvements are proposed 6–9 month operational goals."
    )
    _add_df_table(doc, recs_df[["segment_name", "recommended_action", "estimated_implementation_cost", "measurable_kpi", "target_improvement", "implementation_timeline"]])

    # 18. STABILITY AND MIGRATION ANALYSIS
    _add_heading_1(doc, "18. Stability and Migration Analysis (2024 vs. 2025)")
    doc.add_paragraph(
        f"Period 1 (2024) and Period 2 (2025) feature tables were built independently without future closure leakage and clustered independently using the unified trend growth metric. "
        f"After aligning centroids via the Hungarian algorithm (`linear_sum_assignment`), K-Means achieved {km_ret:.2f}% overall retention ({km_ret_n}/594 retained; {km_mig_n}/594 = {100-km_ret:.2f}% migrated), compared to {rfm_ret:.2f}% for RFM. "
        "Migration patterns align directly with operational shifts: 24 entities moved from High-Volume Digital Performers to Counter-Reliant Moderate Queues (+19.5% volume growth, +6.64 pp SLA breach in Shahdara/etc.), "
        "19 moved from Counter-Reliant Moderate Queues to Surging SLA-Strained Queues (+15.0% volume, +2.46 pp SLA breach), while 6 upgraded from Counter-Reliant to High-Volume Digital Performers (+41.6% volume, -10.54 pp SLA breach driven by Revenue & Property Tax digitization)."
    )
    _add_df_table(doc, stab_sum)
    _add_df_table(doc, stab_seg.loc[stab_seg["model"] == "K-Means Behavioral Clustering"])
    _add_df_table(doc, mig_mat)
    _add_df_table(doc, drivers_df.round(4))
    _add_chart(doc, charts_dir / "18_segment_migration_matrix.png", "Figure 11: Segment Migration Matrix & Retention Rates (2024 → 2025)")
    _add_chart(doc, charts_dir / "19_segment_migration_sankey.png", "Figure 12: Segment Migration Flow Diagram (2024 to 2025)")

    # 19. LIMITATIONS
    _add_heading_1(doc, "19. Limitations")
    for lim in [
        "Synthetic Data Simulation: All 800,000 records are synthetically generated for analytical demonstration; findings illustrate methodology rather than official Delhi Municipal Corporation operational audits.",
        "Non-Monetary Value & Cost Proxies: Fee revenue and payroll expenditures are absent from service logs; operational_value and implementation cost bands rely on priority weights and planning assumptions.",
        "Moderate Cluster Separation: Continuous operational metrics overlap near boundaries (Silhouette 0.2311), requiring periodic monitoring of borderline entities.",
        "Cross-Period Comparison Bounds: Independent annual scaling standardizes each year to its own mean/variance, capturing relative structural shifts rather than absolute system-wide inflation.",
    ]:
        doc.add_paragraph(lim, style="List Bullet")

    # 20. CONCLUSION
    _add_heading_1(doc, "20. Conclusion")
    doc.add_paragraph(
        "Behavioral segmentation identifies three actionable service regimes within the simulated municipal corporation: High-Volume Digital Performers (58.0% of volume, 21.3% SLA breach), "
        "Surging SLA-Strained Queues (25.2% of volume, 56.2% SLA breach, +29.2% YoY growth), and Counter-Reliant Moderate Queues (16.8% of volume, 40.4% SLA breach, 45.7% digital share). "
        "Transitioning from uniform policies to proposed straight-through digital verification, cross-office queue pooling, and CSC pre-validation directly targets SLA compliance and citizen satisfaction."
    )

    # 21. FUTURE SCOPE
    _add_heading_1(doc, "21. Future Scope")
    for fut in [
        "Connect live e-District / MCD 311 production logs (under strict PII anonymization) to recalibrate thresholds empirically.",
        "Integrate ward-level staffing headcounts and socio-demographic density to explain outer-district capacity deficits.",
        "Train supervised early-warning SLA breach classifiers at request intake time to trigger proactive escalations.",
    ]:
        doc.add_paragraph(fut, style="List Bullet")

    # 22. REFERENCES
    _add_heading_1(doc, "22. References")
    for ref in [
        "Open Government Data (OGD) Platform India — https://data.gov.in",
        "DARPG Centralized Public Grievance Redress and Monitoring System (CPGRAMS) — https://pgportal.gov.in",
        "New Delhi Municipal Council (NDMC) Civic Services Portal — https://www.ndmc.gov.in",
        "Scikit-Learn Clustering & Validation Metrics Documentation — https://scikit-learn.org",
    ]:
        doc.add_paragraph(ref, style="List Bullet")

    doc.save(out_path)
    logger.info("Saved formal Word report to %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate formal Word project report.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    generate_word_report(load_config(args.config))


if __name__ == "__main__":
    main()
