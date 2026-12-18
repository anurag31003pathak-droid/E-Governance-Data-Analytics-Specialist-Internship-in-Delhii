"""Integration tests for Streamlit dashboard data loader and filter logic."""

import pandas as pd
import dashboard.app as app


def test_dashboard_data_and_filters():
    data = app.load_dashboard_data()
    req_df = data["req_df"]
    seg_df = data["seg_df"]

    assert len(req_df) > 700_000
    assert len(seg_df) == 594
    assert req_df["kmeans_segment"].isna().sum() == 0

    # Test single-district & single-period filter reconciliation
    sub_req = req_df.loc[(req_df["district"] == "New Delhi") & (req_df["period_label"] == "Period 2 (2025)")]
    assert len(sub_req) > 0
    assert sub_req["sla_breached"].dropna().between(0, 1).all()

    # Test conflicting empty filter safety (District=New Delhi, Office=OFF-SHD-01)
    empty_req = req_df.loc[(req_df["district"] == "New Delhi") & (req_df["office_code"] == "OFF-SHD-01")]
    assert len(empty_req) == 0
    assert pd.isna(empty_req["turnaround_time_clean"].mean())
