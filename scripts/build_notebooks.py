"""Build and optionally execute all 8 Jupyter notebooks in notebooks/."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_ROOT / "notebooks"

SETUP_CODE = """import sys
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Image

from src.utils.config import load_config, resolve_path
cfg = load_config()
pd.set_option("display.max_columns", 30)
"""


def _make_nb(title: str, cells: List[Tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb_cells = [nbf.v4.new_markdown_cell(f"# {title}"), nbf.v4.new_code_cell(SETUP_CODE)]
    for kind, content in cells:
        if kind == "md":
            nb_cells.append(nbf.v4.new_markdown_cell(content))
        else:
            nb_cells.append(nbf.v4.new_code_cell(content))
    nb["cells"] = nb_cells
    return nb


def build_all_notebooks() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    notebooks = {
        "01_data_understanding.ipynb": (
            "Phase 1: Data Understanding & Collection",
            [
                ("md", "## 1. Public Data Investigation & Synthetic Dataset Disclosure\nBefore generating synthetic records, OGD India (`data.gov.in`), Delhi e-District, MCD/NDMC 311, and CPGRAMS were reviewed. Granular request-level municipal logs with citizen IDs and office codes are not publicly downloadable due to citizen PII restrictions. Therefore, an **800,000-record synthetic dataset** (`random_seed = 42`) was generated for analytical demonstration."),
                ("code", "raw_df = pd.read_parquet(resolve_path(cfg['data']['raw_path']))\nprint(f'Shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns')\ndisplay(raw_df.head(5))"),
                ("md", "## 2. Initial Data Quality & Schema Assessment"),
                ("code", "summary = pd.DataFrame({\n    'dtype': raw_df.dtypes.astype(str),\n    'missing_count': raw_df.isna().sum(),\n    'missing_pct': (100 * raw_df.isna().mean()).round(3),\n    'n_unique': raw_df.nunique(dropna=True)\n})\ndisplay(summary)\nprint('Duplicate request_id count:', raw_df['request_id'].duplicated().sum())\nprint('Unique raw service_status values:', raw_df['service_status'].nunique(dropna=False))\nprint('Unique raw office_code values:', raw_df['office_code'].nunique())"),
                ("md", "## 3. Coverage Across Categories, Departments & Districts"),
                ("code", "print('Departments:', raw_df['department'].dropna().nunique())\nprint('Service Types:', raw_df['service_type'].dropna().nunique())\nprint('Raw District Variants:', sorted(raw_df['district'].dropna().unique().tolist())[:15])\ndisplay(raw_df['service_status'].value_counts(dropna=False).head(15).to_frame('count'))"),
            ],
        ),
        "02_data_cleaning.ipynb": (
            "Phase 2: Data Cleaning & Preprocessing",
            [
                ("md", "## 1. Business Rules & Audit Trail\nThis notebook verifies the deterministic preprocessing pipeline (`src/preprocessing/clean_data.py`), including deduplication, mixed-format date parsing, legacy office-code crosswalk (`MCD-OLD-01..05`), strict status rules (never auto-closing missing-closure-date applications), invalid TAT handling, and per-service 99th percentile winsorization."),
                ("code", "audit_df = pd.read_csv(resolve_path(cfg['outputs']['tables_dir']) / 'cleaning_audit_log.csv')\ndisplay(audit_df)"),
                ("md", "## 2. Before-and-After Quality Comparison"),
                ("code", "ba_df = pd.read_csv(resolve_path(cfg['outputs']['tables_dir']) / 'data_quality_before_after.csv')\ndisplay(ba_df)\nmiss_df = pd.read_csv(resolve_path(cfg['outputs']['tables_dir']) / 'missing_value_analysis.csv')\ndisplay(miss_df.pivot(index='column', columns='stage', values='missing_pct').fillna(0))"),
                ("md", "## 3. Outlier Winsorization Summary & Cleaned Verification"),
                ("code", "out_df = pd.read_csv(resolve_path(cfg['outputs']['tables_dir']) / 'outlier_summary.csv')\ndisplay(out_df.head(10))\nclean_df = pd.read_parquet(resolve_path(cfg['data']['clean_path']))\nprint('Cleaned shape:', clean_df.shape)\ndisplay(clean_df['service_status'].value_counts().to_frame('count'))"),
            ],
        ),
        "03_exploratory_data_analysis.ipynb": (
            "Phase 4: Exploratory Data Analysis (EDA)",
            [
                ("md", "## 1. District, Department & Service Demand Summaries\nInspecting cleaned operational performance across Delhi's 11 districts, 6 municipal departments, 18 service types, and 33 zonal offices."),
                ("code", "tables_dir = resolve_path(cfg['outputs']['tables_dir'])\ndisplay(pd.read_csv(tables_dir / 'eda_district_summary.csv'))\ndisplay(pd.read_csv(tables_dir / 'eda_department_summary.csv'))\ndisplay(pd.read_csv(tables_dir / 'eda_service_summary.csv').head(12))"),
                ("md", "## 2. Visual Diagnostics (13 Analytical Charts)"),
                ("code", "charts_dir = resolve_path(cfg['outputs']['charts_dir'])\nfor cname in [\n    '01_service_request_distribution.png',\n    '02_district_request_distribution.png',\n    '05_monthly_request_trends.png',\n    '07_sla_breach_distribution.png',\n    '11_correlation_heatmap.png',\n    '12_turnaround_time_distribution.png',\n    '13_service_performance_comparison.png',\n]:\n    print(cname)\n    display(Image(filename=str(charts_dir / cname), width=750))"),
            ],
        ),
        "04_feature_engineering.ipynb": (
            "Phase 3: Entity-Level Behavioral Feature Engineering",
            [
                ("md", "## 1. Entity Grain Selection: `(office_code, service_type)`\nWe aggregate 786,031 cleaned requests to **594 Office-Service Delivery Units** (33 zonal offices × 18 service types). Each unit maps hierarchically to a single office, district, department, and service type—delivering actionable queue-level granularity and robust sample sizes (~1,323 requests/entity mean).\n\n> **Non-Monetary Value Proxy:** Since municipal e-Governance logs do not carry transaction revenue, `operational_value` is explicitly defined as `sum(service_value_weight)` (Critical=4, High=3, Medium=2, Standard=1)."),
                ("code", "tables_dir = resolve_path(cfg['outputs']['tables_dir'])\ndisplay(pd.read_csv(tables_dir / 'feature_definitions.csv'))"),
                ("md", "## 2. Engineered Entity Dataset Summary Statistics"),
                ("code", "ent_df = pd.read_parquet(resolve_path(cfg['data']['entity_features_path']))\nprint('Entity table shape:', ent_df.shape)\ndisplay(ent_df.head(5))\ndisplay(pd.read_csv(tables_dir / 'feature_summary_stats.csv'))"),
            ],
        ),
        "05_rfm_segmentation.ipynb": (
            "Phase 5: RFM-Style Segmentation",
            [
                ("md", "## 1. Quantile Scoring (R, F, Operational Value)\nNote: Because active municipal service queues receive daily requests, `recency_days` (days since latest request) saturates at 0 days for >75% of entities. Accordingly, `mean_recency_days` (mean age of requests relative to 2025-12-31) captures recent demand momentum without quantile tie collapse."),
                ("code", "rfm_df = pd.read_parquet(resolve_path('data/processed/entity_rfm_segmented.parquet'))\nrfm_sum = pd.read_csv(resolve_path(cfg['outputs']['tables_dir']) / 'rfm_segment_summary.csv')\ndisplay(rfm_sum)\ndisplay(rfm_df[['entity_id','r_score','f_score','v_score','rfm_composite_score','rfm_segment']].head(8))"),
                ("md", "## 2. RFM Visualization"),
                ("code", "display(Image(filename=str(resolve_path(cfg['outputs']['charts_dir']) / '14_rfm_segmentation_overview.png'), width=800))"),
            ],
        ),
        "06_kmeans_clustering.ipynb": (
            "Phase 6: K-Means Behavioral Clustering",
            [
                ("md", "## 1. Feature Screening (Skewness & Multicollinearity)"),
                ("code", "tables_dir = resolve_path(cfg['outputs']['tables_dir'])\ndisplay(pd.read_csv(tables_dir / 'kmeans_feature_selection.csv'))"),
                ("md", "## 2. Optimal Cluster Selection (Elbow & Silhouette Analysis)"),
                ("code", "display(pd.read_csv(tables_dir / 'kmeans_k_evaluation.csv'))\ndisplay(Image(filename=str(resolve_path(cfg['outputs']['charts_dir']) / '15_kmeans_elbow_silhouette.png'), width=800))"),
                ("md", "## 3. Final Clusters & 2D PCA Projection"),
                ("code", "seg_df = pd.read_parquet(resolve_path('data/processed/entity_segmented_final.parquet'))\ndisplay(seg_df['kmeans_segment'].value_counts().to_frame('entity_count'))\ndisplay(Image(filename=str(resolve_path(cfg['outputs']['charts_dir']) / '16_kmeans_pca_clusters.png'), width=820))"),
            ],
        ),
        "07_model_comparison.ipynb": (
            "Phases 7–9: Model Comparison, Segment Profiling & Recommendations",
            [
                ("md", "## 1. RFM vs. K-Means Quantitative Comparison"),
                ("code", "tables_dir = resolve_path(cfg['outputs']['tables_dir'])\ndisplay(pd.read_csv(tables_dir / 'model_comparison_summary.csv'))\ndisplay(pd.read_csv(tables_dir / 'kpi_separation_tests.csv'))"),
                ("md", "## 2. Final Segment Profiles (All 14+ Required Operational KPIs)"),
                ("code", "display(pd.read_csv(tables_dir / 'final_segment_profiles.csv'))\ndisplay(Image(filename=str(resolve_path(cfg['outputs']['charts_dir']) / '17_segment_kpi_profiles.png'), width=800))"),
                ("md", "## 3. Concrete Actionable Recommendations"),
                ("code", "display(pd.read_csv(tables_dir / 'business_recommendations.csv'))"),
            ],
        ),
        "08_stability_analysis.ipynb": (
            "Phase 10: Cross-Period Segment Stability & Migration Analysis",
            [
                ("md", "## 1. Overall Stability Summary (Period 1: 2024 vs. Period 2: 2025)\nPeriod 1 and Period 2 are segmented independently, and Period 2 K-Means centroids are aligned via the Hungarian assignment algorithm before computing migration."),
                ("code", "tables_dir = resolve_path(cfg['outputs']['tables_dir'])\ndisplay(pd.read_csv(tables_dir / 'stability_overall_summary.csv'))\ndisplay(pd.read_csv(tables_dir / 'stability_per_segment.csv'))"),
                ("md", "## 2. Migration Matrix, Drivers & Sankey Visualization"),
                ("code", "display(pd.read_csv(tables_dir / 'segment_migration_matrix.csv', index_col=0))\ndisplay(pd.read_csv(tables_dir / 'migration_drivers.csv'))\ndisplay(Image(filename=str(resolve_path(cfg['outputs']['charts_dir']) / '18_segment_migration_matrix.png'), width=820))\ndisplay(Image(filename=str(resolve_path(cfg['outputs']['charts_dir']) / '19_segment_migration_sankey.png'), width=820))"),
            ],
        ),
    }

    for fname, (title, cells) in notebooks.items():
        nb = _make_nb(title, cells)
        out_path = NB_DIR / fname
        with open(out_path, "w", encoding="utf-8") as fh:
            nbf.write(nb, fh)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_all_notebooks()
