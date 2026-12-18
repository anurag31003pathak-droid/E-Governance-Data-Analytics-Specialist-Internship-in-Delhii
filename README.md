# Citizen Service Segmentation Study

**Data-Driven Strategies for Improving E-Governance Service Delivery**  
*YuvaIntern – E-Governance Data Analytics Specialist Internship | Simulated Delhi Municipal Corporation IT Cell*

---

## 1. Project Overview
Municipal corporations routinely manage hundreds of thousands of citizen service requests across disparate departments, zonal offices, and districts under uniform administrative rules. This project builds a complete, reproducible end-to-end analytics and machine learning pipeline to segment municipal service delivery units by behavioral demand, turnaround efficiency, SLA compliance, citizen grievance friction, and intake channel adoption—translating unsupervised findings into measurable operational interventions.

> **Synthetic Data Disclosure:** After investigating public Indian government open data portals (OGD India `data.gov.in`, Delhi e-District, MCD/NDMC, and DARPG CPGRAMS), granular transaction-level municipal logs with citizen IDs and office codes were confirmed unavailable due to PII confidentiality. Accordingly, this repository generates and analyzes a documented **800,000-record synthetic dataset** (`random_seed = 42`) for analytical demonstration. No synthetic metric is represented as official Delhi Municipal Corporation operational data, and all recommended operational changes (such as proposed DigiLocker API rules or queue pooling) are proposed interventions rather than implemented deployments.

---

## 2. Business Problem & Objectives
Management at the simulated Delhi Municipal Corporation IT Cell suspects:
- Uniform policies waste capacity on stable low-friction queues while overlooking strained outer-district offices.
- Specific departments and zonal offices suffer disproportionately high turnaround times, pendency, and grievances.
- Demand exhibits strong geographic and seasonal skew across the 2024–2025 cycle.

**Primary Objectives:**
1. Generate a realistic 800,000-record citizen service request dataset with embedded data quality anomalies.
2. Clean and audit records with strict business rules (without misclassifying missing-closure-date applications as completed or fabricating SLA breaches on corrupted closure logs).
3. Engineer 18 behavioral features at the `(office_code, service_type)` entity grain (`n = 594`).
4. Perform comprehensive Exploratory Data Analysis (13 statistical visualizations).
5. Build and compare deterministic **RFM-Style Segmentation** vs. **K-Means Behavioral Clustering** (Elbow + Silhouette + Holm-Bonferroni KPI tests + effect sizes).
6. Profile final segments using exact request-weighted denominators, formulate KPI-targeted business recommendations, and validate **2024 → 2025 stability and migration**.
7. Deliver an interactive **Streamlit + Plotly dashboard**, **Word report (`.docx`)**, and **15-slide PowerPoint presentation (`.pptx`)**.

---

## 3. Technology Stack
- **Language & Core:** Python 3.13, Pandas, NumPy, PyArrow, PyYAML, Joblib
- **Machine Learning & Statistics:** Scikit-learn (`StandardScaler`, `KMeans`, `PCA`, `silhouette_score`), SciPy (`f_oneway`, `kruskal`, `linear_sum_assignment`)
- **Visualization & Dashboard:** Matplotlib, Seaborn, Plotly, Streamlit
- **Reporting & Notebooks:** `python-docx`, `python-pptx`, Jupyter Notebook, `nbconvert`, `pytest`

---

## 4. Key Analytical Results

| Metric / Deliverable | Observed Project Outcome |
|---|---|
| Raw / Cleaned Request Volume | **800,000** raw records → **786,031** cleaned records (**1,969** quarantined; **12,000** duplicates removed) |
| Status Breakdown | **614,310** Closed (78.15%) · **87,431** Open/Pending (11.12%) · **52,633** Rejected (6.70%) · **31,657** Cancelled (4.03%) |
| Overall Operational KPIs | Avg TAT: **10.24 days** (median **5.8**) · SLA Breach: **33.29%** (`778,891` valid SLA rows) · Grievance Rate: **14.57%** · Grievance Closure: **77.45%** |
| Analytical Entity Grain | **594** Office-Service Delivery Units (`33` zonal offices × `18` services across `11` districts & `6` departments) |
| RFM vs. K-Means Comparison | K-Means (`k=3`) achieves moderate behavioral compactness (Silhouette **0.2311** vs **0.0474** for RFM), stronger KPI separation (SLA spread **35.76 pp** vs **16.75 pp**), and 10/10 Holm-corrected KPIs (`p < 0.01`) |
| Final Segments (`k = 3`) | **High-Volume Digital Performers** (`272` units, `58.02%` vol, `21.30%` SLA breach) · **Surging SLA-Strained Queues** (`166` units, `25.22%` vol, `56.16%` SLA breach, `+29.21%` YoY growth) · **Counter-Reliant Moderate Queues** (`156` units, `16.76%` vol, `40.35%` SLA breach) |
| Cross-Period Stability (2024 → 2025) | **87.04%** K-Means retention (`517/594` retained, `12.96%` migrated) vs. **67.00%** RFM retention |

### Visual Highlights
![K-Means PCA Clusters](outputs/charts/16_kmeans_pca_clusters.png)
![Segment Migration Sankey](outputs/charts/19_segment_migration_sankey.png)

---

## 5. Repository Structure
```text
citizen-service-segmentation/
├── config.yaml                           # Reproducible pipeline & model configuration
├── requirements.txt                      # Python dependencies
├── YUVAINTERN_SUBMISSION_DESCRIPTION.txt # Internship portal submission summary (>200 words)
├── data/
│   ├── README.md                         # Public data investigation & synthetic data dictionary
│   ├── raw/                              # Raw parquet (gitignored) + 5,000-row sample CSV
│   └── processed/                        # Cleaned & entity feature parquets (gitignored)
├── notebooks/                            # 8 executed Jupyter notebooks (Phases 1–10)
├── src/
│   ├── data/                             # Metadata registry & 800k synthetic generator
│   ├── preprocessing/                    # Deterministic cleaning & audit tables
│   ├── features/                         # Entity-level behavioral & RFM feature engineering
│   ├── analysis/                         # EDA summary tables & pipeline
│   ├── segmentation/                     # RFM scoring & K-Means clustering
│   ├── evaluation/                       # Model comparison, profiling, recommendations, stability
│   └── visualization/                    # Publication-grade EDA, cluster & Sankey charts
├── models/                               # Persisted metadata (joblib binaries gitignored)
├── dashboard/
│   └── app.py                            # 12-section interactive Streamlit + Plotly dashboard
├── outputs/
│   ├── charts/                           # 19 analytical PNG visualizations
│   └── tables/                           # Audited CSV tables across all phases
├── docs/
│   ├── project_report.docx               # Formal 22-section Word technical report
│   ├── business_presentation.pptx        # 15-slide executive PowerPoint presentation
│   ├── methodology.md                    # Technical methodology note
│   └── FINAL_PROJECT_AUDIT_REPORT.md     # Independent end-to-end verification audit
├── scripts/
│   ├── run_full_pipeline.py              # End-to-end pipeline orchestrator
│   ├── generate_word_report.py           # Automated .docx report builder
│   ├── generate_presentation.py          # Automated .pptx deck builder
│   └── build_notebooks.py                # Notebook generator
└── tests/                                # Pytest unit & integration test suite
```

---

## 6. Installation & Reproduction

### Setup Virtual Environment
```bash
git clone https://github.com/anurag31003pathak-droid/E-Governance-Data-Analytics-Specialist-Internship-in-Delhii.git
cd E-Governance-Data-Analytics-Specialist-Internship-in-Delhii
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Complete End-to-End Pipeline
Regenerates the 800,000-record dataset, runs preprocessing, feature engineering, EDA, RFM, K-Means, stability analysis, charts, Word report, and PowerPoint deck:
```bash
python3 -m scripts.run_full_pipeline
```

### Run Unit Tests
```bash
pytest -v
```

### Launch Interactive Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

### Execute Notebooks
```bash
jupyter notebook notebooks/
```

---

## 7. Reports & Deliverables
- **Word Report:** [docs/project_report.docx](docs/project_report.docx)
- **Executive Presentation:** [docs/business_presentation.pptx](docs/business_presentation.pptx)
- **Technical Methodology:** [docs/methodology.md](docs/methodology.md)
- **Independent Audit Report:** [docs/FINAL_PROJECT_AUDIT_REPORT.md](docs/FINAL_PROJECT_AUDIT_REPORT.md)
- **Dataset Documentation:** [data/README.md](data/README.md)

---

## 8. Limitations & Future Scope
- **Limitations:** Synthetic simulation data cannot replace live municipal audit logs; fee revenue and staffing payroll are absent and represented via non-monetary priority weights and relative cost-band planning assumptions; K-Means shows moderate separation (`Silhouette = 0.2311`) across continuous operational queues.
- **Future Scope:** Live API ingestion from e-District/MCD 311 portals under PII anonymization, ward-level staffing headcount ratios, and supervised SLA-breach early-warning models at ticket intake.
