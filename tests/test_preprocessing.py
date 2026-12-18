"""Unit tests for data cleaning business rules and audit trail."""

import pandas as pd
from src.preprocessing.clean_data import clean_service_requests


def test_cleaning_business_rules():
    raw = pd.DataFrame(
        [
            # Duplicate row
            {
                "request_id": "R1", "citizen_id": "C1", "service_type": "Property Tax Assessment",
                "department": "Revenue & Property Tax", "office_code": "MCD-OLD-01",
                "district": " central delhi ", "request_date": "15/03/2024", "closure_date": "2024-03-20",
                "turnaround_time": 5.0, "service_status": "COMPLETED", "application_channel": "web",
                "grievance_flag": 0, "grievance_closed": None, "sla_days": 15, "sla_breached": 0.0,
                "service_priority": "High", "service_value_weight": 3.0,
            },
            {
                "request_id": "R1", "citizen_id": "C1", "service_type": "Property Tax Assessment",
                "department": "Revenue & Property Tax", "office_code": "MCD-OLD-01",
                "district": "central delhi", "request_date": "15/03/2024", "closure_date": "2024-03-20",
                "turnaround_time": 5.0, "service_status": "COMPLETED", "application_channel": "web",
                "grievance_flag": 0, "grievance_closed": None, "sla_days": 15, "sla_breached": 0.0,
                "service_priority": "High", "service_value_weight": 3.0,
            },
            # Missing closure_date with Pending/N/A must NOT become Closed
            {
                "request_id": "R2", "citizen_id": "C2", "service_type": "Building Plan Approval",
                "department": "Town Planning & Building", "office_code": "OFF-STH-01",
                "district": "South Delhi", "request_date": "2025-01-10", "closure_date": None,
                "turnaround_time": None, "service_status": "N/A", "application_channel": "Counter",
                "grievance_flag": 1, "grievance_closed": 0.0, "sla_days": 45, "sla_breached": 1.0,
                "service_priority": "High", "service_value_weight": 3.0,
            },
            # Negative turnaround date error
            {
                "request_id": "R3", "citizen_id": "C3", "service_type": "General Trade License",
                "department": "Licensing & Trade", "office_code": "OFF-EST-01",
                "district": "East Delhi", "request_date": "2025-05-10", "closure_date": "2025-05-05",
                "turnaround_time": -5.0, "service_status": "Closed", "application_channel": "CSC",
                "grievance_flag": 0, "grievance_closed": None, "sla_days": 15, "sla_breached": 0.0,
                "service_priority": "High", "service_value_weight": 3.0,
            },
            # Future invalid date (quarantined)
            {
                "request_id": "R4", "citizen_id": "C4", "service_type": "General Trade License",
                "department": "Licensing & Trade", "office_code": "OFF-EST-01",
                "district": "East Delhi", "request_date": "2027-01-01", "closure_date": None,
                "turnaround_time": None, "service_status": "Open", "application_channel": "Web Portal",
                "grievance_flag": 0, "grievance_closed": None, "sla_days": 15, "sla_breached": 0.0,
                "service_priority": "High", "service_value_weight": 3.0,
            },
        ]
    )

    clean_df, quarantine_df, audit = clean_service_requests(raw)
    assert len(clean_df) == 3
    assert len(quarantine_df) == 1

    r1 = clean_df.loc[clean_df["request_id"] == "R1"].iloc[0]
    assert r1["office_code"] == "OFF-CEN-01"
    assert r1["district"] == "Central Delhi"
    assert r1["service_status"] == "Closed"
    assert r1["application_channel"] == "Web Portal"
    assert r1["turnaround_time_raw"] == 5.0

    r2 = clean_df.loc[clean_df["request_id"] == "R2"].iloc[0]
    assert r2["service_status"] == "Pending"
    assert pd.isna(r2["turnaround_time_raw"])

    r3 = clean_df.loc[clean_df["request_id"] == "R3"].iloc[0]
    assert pd.isna(r3["closure_date"])
    assert pd.isna(r3["turnaround_time_raw"])
    # Resolved status with missing/corrupted closure date must not fabricate an SLA breach
    assert pd.isna(r3["sla_breached"])
    assert "cleaning_audit_log" in audit
