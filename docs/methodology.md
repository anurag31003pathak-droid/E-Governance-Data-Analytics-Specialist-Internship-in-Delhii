# Technical Methodology: Citizen Service Segmentation Study

## 1. Data Sourcing & Simulation Design
Public Indian e-Governance portals (OGD India `data.gov.in`, Delhi e-District statistics, MCD/NDMC portals, and DARPG CPGRAMS monthly reports) publish aggregated counts rather than individual-level transactional logs due to citizen PII protection. To enable end-to-end methodological demonstration without misrepresenting simulated data as official municipal data, a deterministic **800,000-record synthetic dataset** (`random_seed = 42`) was engineered across 24 months (`2024-01-01` to `2025-12-31`), 11 Delhi districts, 6 municipal departments, 18 service types, and 33 zonal offices.

## 2. Deterministic Preprocessing Rules
1. **Deduplication:** Drop duplicate `request_id` rows keeping the first occurrence (`12,000` duplicates removed).
2. **Date Validation:** Parse mixed `YYYY-MM-DD` and `DD/MM/YYYY` strings; quarantine records with missing, unparseable, or out-of-window dates (`1,182` rows).
3. **Metadata Standardization:** Canonicalize district casing/whitespace and intake channels; quarantine rows missing valid district or service type (`787` rows).
4. **Office Code Crosswalk:** Remap 5 legacy pre-July 2024 codes (`MCD-OLD-01`..`05`) to current codes (`29,783` rows).
5. **Status & Closure Business Rules:** Standardize 22 raw status strings into `Closed`, `Pending`, `Open`, `Rejected`, and `Cancelled`. Applications without `closure_date` are **never** blindly classified as `Closed`.
6. **Turnaround, SLA & Outlier Handling:** Nullify negative turnaround errors (`closure_date < request_date`), compute `turnaround_time_raw` only for valid closures, apply per-service 99th percentile upper winsorization (`turnaround_time_clean`), compute pending-age SLA breach only for genuinely unresolved (`Open`/`Pending`) applications, and set `sla_breached = NaN` on resolved records with missing/corrupted closure dates (`7,140` rows) rather than fabricating breach status.

## 3. Entity Grain & Non-Monetary Value Proxy
Requests are aggregated to **`(office_code, service_type)`** (`n = 594` Office-Service Delivery Units). Because municipal service logs do not carry fee revenue, `operational_value` is defined explicitly as `sum(service_value_weight)` where `Critical = 4`, `High = 3`, `Medium = 2`, and `Standard = 1`. To ensure strict mathematical consistency across 24-month and 12-month windows, `request_growth_rate` uses the annualized monthly OLS demand trend slope (`12 * slope / mean_monthly_requests`), while `yoy_growth_rate` (`2025 vs 2024`) is retained separately for full-window profiling.

## 4. RFM vs. K-Means Methodology
- **RFM-Style Scoring:** Quintile scores (1–5) using `mean_recency_days` (chosen because latest-request `recency_days` saturates at 0 days for >75% of daily active queues), `frequency`, and `operational_value`.
- **K-Means Clustering:** Candidate features screened for skewness (`log1p`) and multicollinearity (`|r| >= 0.85` pruned), scaled with `StandardScaler`, evaluated across `k = 2..8`, and selected at `k = 3` (highest Silhouette `0.2311`, highest Calinski-Harabasz `194.76`, largest Elbow gain drop `160.98`, minimum share `26.26%`). Model comparison uses Holm-Bonferroni corrected ANOVA and Kruskal-Wallis tests alongside $\eta^2$ and $\varepsilon^2$ effect sizes.

## 5. Cross-Period Stability (2024 vs. 2025)
Period 1 (2024) and Period 2 (2025) feature tables are built without future closure leakage (`closure_date > period_end` treated as unresolved as of `period_end`). Independent K-Means centroids are aligned via the Hungarian assignment algorithm (`scipy.optimize.linear_sum_assignment`) before computing retention (`87.04%`, `517/594`) and migration (`12.96%`, `77/594`).
