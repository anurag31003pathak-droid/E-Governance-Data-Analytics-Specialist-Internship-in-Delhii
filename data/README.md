# Dataset Documentation & Provenance

## 1. Public Open Data Investigation Summary

Prior to synthetic dataset generation, an investigation of public Indian e-Governance and municipal datasets was conducted across:

- **Open Government Data (OGD) Platform India (`data.gov.in`)**: Hosts aggregate urban development and public grievance summary tables (monthly receipt/disposal statistics), but does not provide granular transaction-level municipal request logs.
- **Delhi e-District & MCD / NDMC 311 Portals**: Individual citizen service requests contain personally identifiable information (PII) and confidential applicant attributes; only macro-level annual/monthly aggregates are published openly.
- **CPGRAMS (DARPG Public Grievance Reports / Dataful extracts)**: Publishes ministry- and state-level aggregate monthly receipt, disposal, and pendency counts rather than 800,000-row micro-level operational logs with office codes, turnaround times, SLA thresholds, and application channels.

## 2. Synthetic Dataset Statement

> **Disclosure:** Because granular transaction-level municipal service logs with citizen IDs, office codes, SLAs, and turnaround times are restricted for citizen privacy, this project uses a **synthetically generated 800,000-record dataset** (`random_seed = 42`) created specifically for analytical demonstration of a simulated Delhi Municipal Corporation IT Cell. **All records, patterns, and metrics are synthetic and must not be represented as official Delhi Municipal Corporation operational data.**

## 3. Dataset Regeneration

To regenerate the raw dataset and full processed outputs locally:

```bash
python -m scripts.run_full_pipeline
```

Large Parquet files (`data/raw/citizen_service_requests_raw.parquet` and `data/processed/*.parquet`) are excluded from version control via `.gitignore` to keep the GitHub repository lightweight. A 5,000-row sample (`data/raw/citizen_service_requests_sample.csv`) is retained for quick schema inspection.

## 4. Data Dictionary (`citizen_service_requests_raw`)

| Column | Type | Description |
|---|---|---|
| `request_id` | string | Unique request identifier (contains ~1.5% intentional duplicates in raw data) |
| `citizen_id` | string | Anonymized citizen hash identifier (`CIT-XXXXXXXX`) |
| `service_type` | string | Name of the municipal service (18 services across 6 departments) |
| `department` | string | Municipal department responsible (`Revenue & Property Tax`, `Civic Health & Sanitation`, `Engineering & Infrastructure`, `Town Planning & Building`, `Licensing & Trade`, `Citizen Certificates & Welfare`) |
| `office_code` | string | Zonal office code (33 active offices; raw data includes 5 legacy pre-July 2024 codes) |
| `district` | string | One of 11 Delhi administrative districts (raw data includes intentional casing/whitespace inconsistencies) |
| `request_date` | string/datetime | Date request was submitted (`2024-01-01` to `2025-12-31`, plus intentional format noise and invalid dates) |
| `closure_date` | string/datetime | Date request was closed/resolved (`NaT`/null for open, pending, or corrupted records) |
| `turnaround_time` | float | Recorded turnaround time in days (`closure_date - request_date`; includes negative errors and right-tail outliers) |
| `service_status` | string | Raw free-text status (`Closed`, `COMPLETED`, `Pending`, `pendng`, `In Progress`, `Open`, `Rejected`, `Cancelled`, etc.) |
| `application_channel` | string | Intake channel (`Web Portal`, `Mobile App`, `CSC / Facilitation Center`, `Zonal Counter`, with casing/alias variations) |
| `grievance_flag` | int (0/1) | Whether the citizen lodged a grievance/escalation for the request |
| `grievance_closed` | float (0/1/NaN) | Whether the grievance was resolved (only applicable when `grievance_flag == 1`) |
| `sla_days` | int | Statutory Service Level Agreement deadline in days |
| `sla_breached` | float (0/1/NaN) | Whether turnaround exceeded `sla_days` (or pending age exceeded `sla_days`) |
| `service_priority` | string | Operational priority tier (`Critical`, `High`, `Medium`, `Standard`) |
| `service_value_weight` | float | Explicit operational value proxy weight (1.0–4.0, non-monetary) |
