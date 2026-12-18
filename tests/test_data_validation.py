"""Unit tests for synthetic data generation and raw schema validation."""

import pandas as pd
from src.data.generate_dataset import generate_synthetic_dataset


def test_generate_dataset_reproducible_and_schema():
    df1 = generate_synthetic_dataset(n_records=2000, seed=42)
    df2 = generate_synthetic_dataset(n_records=2000, seed=42)

    assert len(df1) == 2000
    pd.testing.assert_frame_equal(df1, df2)

    expected_cols = {
        "request_id",
        "citizen_id",
        "service_type",
        "department",
        "office_code",
        "district",
        "request_date",
        "closure_date",
        "turnaround_time",
        "service_status",
        "application_channel",
        "grievance_flag",
        "grievance_closed",
        "sla_days",
        "sla_breached",
        "service_priority",
        "service_value_weight",
    }
    assert expected_cols.issubset(set(df1.columns))
    # Verify intentional duplicates and anomalies exist in raw data
    assert df1["request_id"].duplicated().sum() > 0
    assert df1["closure_date"].isna().sum() > 0
