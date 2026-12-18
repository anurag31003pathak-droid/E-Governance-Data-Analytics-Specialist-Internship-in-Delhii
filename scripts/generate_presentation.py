"""Phase 13: Generate 15-slide executive PowerPoint deck (docs/business_presentation.pptx)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x00, 0x80, 0x80)
CORAL = RGBColor(0xD1, 0x49, 0x5B)
DARK = RGBColor(0x1E, 0x29, 0x3B)
LIGHT_BG = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _add_header(slide, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.33), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.14), Inches(12.1), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = subtitle
        r2.font.size = Pt(12)
        r2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)


def _add_bullets(slide, left: float, top: float, width: float, height: float, bullets: List[str], font_size: int = 15) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, b in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.size = Pt(font_size)
        r.font.color.rgb = DARK


def _add_kpi_box(slide, left: float, top: float, width: float, height: float, label: str, value: str, accent: RGBColor = TEAL) -> None:
    card = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = accent
    card.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.15), Inches(top + 0.15), Inches(width - 0.3), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = value
    r1.font.size = Pt(24)
    r1.font.bold = True
    r1.font.color.rgb = accent
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(11.5)
    r2.font.color.rgb = DARK


def _add_table(slide, left: float, top: float, width: float, height: float, df: pd.DataFrame) -> None:
    rows, cols = df.shape[0] + 1, df.shape[1]
    tbl = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height)).table
    for j, col in enumerate(df.columns):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
        p = c.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = str(col).replace("_", " ").title()
        r.font.size = Pt(10.2)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, col in enumerate(df.columns):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = LIGHT_BG if i % 2 == 0 else WHITE
            val = row[col]
            txt = f"{val:,.3f}" if isinstance(val, float) and abs(val) < 10 else (f"{val:,.2f}" if isinstance(val, float) else str(val))
            p = c.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = txt
            r.font.size = Pt(9.8)
            r.font.color.rgb = DARK


def generate_presentation(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    charts_dir = resolve_path(cfg["outputs"]["charts_dir"])
    out_path = resolve_path(cfg["outputs"]["docs_dir"]) / "business_presentation.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_parquet(resolve_path(cfg["data"]["clean_path"]))
    ba_df = pd.read_csv(tables_dir / "data_quality_before_after.csv")
    rfm_df = pd.read_csv(tables_dir / "rfm_segment_summary.csv")
    prof_df = pd.read_csv(tables_dir / "final_segment_profiles.csv")
    comp_df = pd.read_csv(tables_dir / "model_comparison_summary.csv")
    recs_df = pd.read_csv(tables_dir / "business_recommendations.csv")
    stab_sum = pd.read_csv(tables_dir / "stability_overall_summary.csv")

    total_clean = len(clean_df)
    sla_pct = float(clean_df["sla_breached"].mean() * 100)
    avg_tat = float(clean_df["turnaround_time_clean"].mean())
    griev_close = float(clean_df.loc[clean_df["grievance_flag"] == 1, "grievance_closed"].mean() * 100)
    km_ret = float(stab_sum.loc[stab_sum["model"] == "K-Means Behavioral Clustering", "retention_pct"].iloc[0])
    km_ret_n = int(stab_sum.loc[stab_sum["model"] == "K-Means Behavioral Clustering", "retained_entities"].iloc[0])
    km_mig_n = int(stab_sum.loc[stab_sum["model"] == "K-Means Behavioral Clustering", "migrated_entities"].iloc[0])
    rfm_ret = float(stab_sum.loc[stab_sum["model"] == "RFM-Style Rule Segmentation", "retention_pct"].iloc[0])
    km_sil = float(comp_df.loc[comp_df["model"] == "K-Means Behavioral Clustering", "silhouette_in_feature_space"].iloc[0])
    rfm_sil = float(comp_df.loc[comp_df["model"] == "RFM-Style Rule Segmentation", "silhouette_in_feature_space"].iloc[0])
    sla_spread_km = float(comp_df.loc[comp_df["model"] == "K-Means Behavioral Clustering", "sla_breach_spread"].iloc[0] * 100)
    sla_spread_rfm = float(comp_df.loc[comp_df["model"] == "RFM-Style Rule Segmentation", "sla_breach_spread"].iloc[0] * 100)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tb = s1.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(3.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = "CITIZEN SERVICE SEGMENTATION STUDY"
    r.font.size = Pt(38)
    r.font.bold = True
    r.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.space_before = Pt(12)
    r2 = p2.add_run()
    r2.text = "Data-Driven Strategies for Improving E-Governance Service Delivery"
    r2.font.size = Pt(22)
    r2.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
    p3 = tf.add_paragraph()
    p3.space_before = Pt(26)
    r3 = p3.add_run()
    r3.text = (
        f"Delhi Municipal Corporation IT Cell (Simulated)  |  YuvaIntern E-Governance Analytics\n"
        f"800,000 Raw / {total_clean:,} Cleaned Synthetic Citizen Service Requests (2024–2025)"
    )
    r3.font.size = Pt(14)
    r3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Slide 2: Executive Summary
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Executive Summary", "From uniform municipal administration to targeted behavioral service governance")
    _add_kpi_box(s2, 0.6, 1.35, 2.8, 1.25, "Cleaned Requests (2024–25)", f"{total_clean:,}", NAVY)
    _add_kpi_box(s2, 3.7, 1.35, 2.8, 1.25, "Overall SLA Breach Rate", f"{sla_pct:.1f}%", CORAL)
    _add_kpi_box(s2, 6.8, 1.35, 2.8, 1.25, "Mean Turnaround Time", f"{avg_tat:.1f} days", TEAL)
    _add_kpi_box(s2, 9.9, 1.35, 2.8, 1.25, "K-Means Stability (YoY)", f"{km_ret:.1f}%", NAVY)
    _add_bullets(
        s2, 0.6, 2.95, 12.1, 4.0,
        [
            "Analyzed 594 Office × Service Delivery Units across 11 Delhi districts, 6 departments, 18 services, and 33 zonal offices.",
            f"K-Means (k=3) achieves moderate behavioral separation (Silhouette {km_sil:.4f}) and strong KPI spread ({sla_spread_km:.1f} pp SLA spread vs. {sla_spread_rfm:.1f} pp for RFM) with {km_ret:.1f}% YoY retention.",
            "58.0% of request volume flows through High-Volume Digital Performers (21.3% SLA breach), while 25.2% flows through Surging SLA-Strained Queues (56.2% SLA breach, +29.2% YoY growth).",
            "Proposed interventions—API straight-through processing, cross-office workload pooling, and CSC pre-validation—target root bottlenecks without blanket staffing.",
        ],
        font_size=15,
    )

    # Slide 3: Business Problem
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "Business Problem", "Why uniform resource allocation fails municipal citizens")
    _add_bullets(
        s3, 0.7, 1.5, 11.9, 5.2,
        [
            "One-size-fits-all governance: All 33 zonal offices and 18 service categories currently receive uniform SLA monitoring and staffing.",
            "Hidden outer-district strain: North East Delhi (44.6% SLA breach) and Shahdara (43.1% SLA breach) face severe delays vs. New Delhi (20.8%).",
            "Service-level bottlenecks: Town Planning & Engineering services face 46%–59% SLA breach rates and 26%–39% grievance incidence.",
            "Channel friction: Counter-heavy and strained queues average ~70%–71% grievance closure vs. 87.9% in digitized hubs.",
            "Objective: Replace uniform administration with an evidence-backed behavioral segmentation and monitoring framework.",
        ],
        font_size=16,
    )

    # Slide 4: Project Objectives
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Project Objectives", "End-to-end analytical roadmap")
    _add_bullets(
        s4, 0.7, 1.5, 11.9, 5.4,
        [
            "Data Foundation: Audit public Indian open portals; build a documented 800,000-record synthetic municipal dataset (seed=42).",
            "Quality Engineering: Deduplicate, standardize statuses via strict closure-date rules, crosswalk legacy office codes, and winsorize outliers.",
            "Feature & EDA Discovery: Engineer 18 behavioral features at the Office × Service grain and diagnose geographic/seasonal bottlenecks.",
            "Dual Segmentation: Compare deterministic RFM scoring vs. K-Means clustering (Elbow + Silhouette + Holm-Bonferroni KPI tests).",
            "Validation & Delivery: Verify 2024→2025 stability, launch Streamlit dashboard, and deliver formal Word and PowerPoint reports.",
        ],
        font_size=16,
    )

    # Slide 5: Dataset Overview
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Dataset Overview", "Synthetic demonstration dataset reflecting Delhi Municipal Corporation structure")
    _add_bullets(
        s5, 0.6, 1.4, 5.5, 5.5,
        [
            "Public Portal Review: OGD India, Delhi e-District, MCD/NDMC, and CPGRAMS publish macro aggregates only; micro logs are PII-restricted.",
            f"Scale: 800,000 raw records (2024–2025); {total_clean:,} valid records post-cleaning.",
            "Hierarchy: 11 Districts → 33 Zonal Offices × 18 Service Types (6 Departments) = 594 Delivery Units.",
            "Realistic Complexity: Monsoon & fiscal seasonality, legacy office codes, mixed date formats, skewed TATs, and 2025 capacity shifts.",
        ],
        font_size=14,
    )
    s5.shapes.add_picture(str(charts_dir / "01_service_request_distribution.png"), Inches(6.3), Inches(1.3), width=Inches(6.6))

    # Slide 6: Data Quality & Preprocessing
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Data Quality & Preprocessing", "Auditable cleaning pipeline preserving operational integrity")
    _add_table(s6, 0.6, 1.4, 6.2, 4.6, ba_df)
    s6.shapes.add_picture(str(charts_dir / "09_missing_value_analysis.png"), Inches(7.0), Inches(1.4), width=Inches(5.8))

    # Slide 7: Key EDA Findings
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Key EDA Findings", "Sharp geographic, service-type, and seasonal disparities")
    s7.shapes.add_picture(str(charts_dir / "02_district_request_distribution.png"), Inches(0.5), Inches(1.35), width=Inches(6.1))
    s7.shapes.add_picture(str(charts_dir / "13_service_performance_comparison.png"), Inches(6.75), Inches(1.35), width=Inches(6.1))
    _add_bullets(
        s7, 0.6, 5.5, 12.1, 1.5,
        [
            f"Overall SLA breach is {sla_pct:.1f}% (grievance closure {griev_close:.1f}%); Encroachment & Demolition (59.2% breach) and outer districts drive disproportionate delays.",
        ],
        font_size=14,
    )

    # Slide 8: Feature Engineering
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Feature Engineering", "594 Office × Service Delivery Units with 18 behavioral indicators")
    _add_bullets(
        s8, 0.6, 1.4, 5.8, 5.5,
        [
            "Entity Grain: (office_code, service_type) bridges high-level departments and operational queues.",
            "RFM Proxies: Mean Demand Recency (days), Request Frequency, and Non-Monetary Operational Value (priority-weighted volume).",
            "Operational KPIs: TAT-to-SLA ratio, SLA breach rate, pending rate, grievance rate & closure rate, unified trend growth, seasonal CV, digital share.",
            "Collinearity Pruning: Automated |r| >= 0.85 screening + log1p skewness transform yields 6 orthogonal clustering inputs.",
        ],
        font_size=14,
    )
    s8.shapes.add_picture(str(charts_dir / "11_correlation_heatmap.png"), Inches(6.6), Inches(1.25), width=Inches(6.3))

    # Slide 9: RFM Segmentation
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "RFM-Style Segmentation", "Demand-tier view across 5 transparent rule-based segments")
    _add_table(s9, 0.5, 1.35, 6.2, 4.5, rfm_df[["rfm_segment", "entity_count", "entity_pct", "volume_pct", "sla_breach_rate"]].round(3))
    s9.shapes.add_picture(str(charts_dir / "14_rfm_segmentation_overview.png"), Inches(6.85), Inches(1.4), width=Inches(6.1))

    # Slide 10: K-Means Clustering
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "K-Means Behavioral Clustering", "Objective k=3 selection confirmed by Elbow & Silhouette metrics")
    s10.shapes.add_picture(str(charts_dir / "15_kmeans_elbow_silhouette.png"), Inches(0.5), Inches(1.3), width=Inches(6.1))
    s10.shapes.add_picture(str(charts_dir / "16_kmeans_pca_clusters.png"), Inches(6.75), Inches(1.3), width=Inches(6.1))
    _add_bullets(
        s10, 0.6, 5.2, 12.1, 1.8,
        [
            f"k=3 selected: highest Silhouette ({km_sil:.4f}, moderate continuous separation), highest Calinski-Harabasz (194.8), largest Elbow drop (161.0), min share 26.3%.",
            f"Model Comparison: K-Means achieves stronger operational separation (SLA spread {sla_spread_km:.1f} pp vs. {sla_spread_rfm:.1f} pp; all 10 KPIs Holm-corrected p < 0.01).",
        ],
        font_size=14,
    )

    # Slide 11: Final Segment Profiles
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "Final Segment Profiles", "Three behaviorally distinct municipal service delivery regimes")
    _add_table(
        s11, 0.5, 1.3, 12.3, 2.2,
        prof_df[["segment_name", "entity_count", "pct_total_volume", "avg_turnaround_time", "sla_breach_rate", "grievance_rate", "growth_rate", "digital_channel_share"]].round(3),
    )
    s11.shapes.add_picture(str(charts_dir / "17_segment_kpi_profiles.png"), Inches(1.8), Inches(3.65), width=Inches(9.6))

    # Slide 12: Segment Migration & Stability
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "Segment Stability & Migration (2024 → 2025)", f"K-Means achieves {km_ret:.2f}% cross-period retention with clear operational drivers")
    s12.shapes.add_picture(str(charts_dir / "18_segment_migration_matrix.png"), Inches(0.5), Inches(1.35), width=Inches(6.2))
    s12.shapes.add_picture(str(charts_dir / "19_segment_migration_sankey.png"), Inches(6.85), Inches(1.35), width=Inches(6.0))
    _add_bullets(
        s12, 0.6, 5.25, 12.1, 1.8,
        [
            f"{km_ret_n} of 594 entities ({km_ret:.2f}%) retained their segment vs. {rfm_ret:.2f}% for RFM; {km_mig_n} migrated (24 slipped into Counter-Reliant Queues, while 18 upgraded into Digital Performers).",
        ],
        font_size=14,
    )

    # Slide 13: Recommended Actions
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "Proposed Business Recommendations", "Concrete, measurable interventions anchored to segment bottlenecks")
    _add_table(
        s13, 0.5, 1.4, 12.3, 5.3,
        recs_df[["segment_name", "recommended_action", "estimated_implementation_cost", "target_improvement", "implementation_timeline"]],
    )

    # Slide 14: Expected Operational Impact
    s14 = prs.slides.add_slide(blank)
    _add_header(s14, "Proposed Execution Roadmap & Dashboard", "Phased 0–9 month planning assumptions & interactive Streamlit analytics")
    _add_bullets(
        s14, 0.7, 1.5, 11.9, 5.3,
        [
            "Immediate Priority (0–6 Months): Proposed dynamic queue pooling + T-48h SLA alerts for Surging SLA-Strained Queues (target: -15 pp SLA breach).",
            "Quick Win (3–6 Months): Proposed straight-through DigiLocker API processing for High-Volume Digital Performers (planning assumption: 20–30% officer capacity freed).",
            "Standardization Wave (3–9 Months): Proposed mandatory CSC/counter pre-validation + 5-day grievance SLA for Counter-Reliant Queues (target: >=88% closure).",
            "Executive Visibility: Interactive 12-module Streamlit + Plotly dashboard enables weekly district, office, service, and migration tracking.",
        ],
        font_size=15,
    )

    # Slide 15: Conclusion
    s15 = prs.slides.add_slide(blank)
    _add_header(s15, "Conclusion & Next Steps", "Embedding data-driven governance across Delhi Municipal Corporation")
    _add_bullets(
        s15, 0.7, 1.6, 11.9, 5.0,
        [
            f"Replaces uniform service policies with an evidence-backed, {km_ret:.1f}%-stable behavioral segmentation framework.",
            "Demonstrates how open-source Python, scikit-learn, and Plotly empower civic IT cells to isolate bottlenecks early (synthetic demo).",
            "Next Steps: Validate thresholds against live anonymized MCD/e-District logs and pilot queue pooling in North East & Shahdara districts.",
        ],
        font_size=16,
    )

    prs.save(out_path)
    logger.info("Saved 15-slide business presentation to %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate executive PowerPoint deck.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    generate_presentation(load_config(args.config))


if __name__ == "__main__":
    main()
