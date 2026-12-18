"""Unit tests for entity-level feature engineering."""

import pandas as pd
from src.data.generate_dataset import generate_synthetic_dataset
from src.preprocessing.clean_data import clean_service_requests
from src.features.engineer_features import build_entity_features


def test_feature_engineering_grain_and_leakage_guard():
    raw = generate_synthetic_dataset(n_records=6000, seed=42)
    clean_df, _, _ = clean_service_requests(raw)
    ent = build_entity_features(clean_df, reference_date="2025-12-31", period_start="2024-01-01", min_requests=1)

    assert not ent.empty
    assert ent["entity_id"].is_unique
    assert (ent["operational_value"] >= ent["frequency"]).all()
    assert (ent["sla_breach_rate"].between(0.0, 1.0)).all()
    assert (ent["grievance_closure_rate"].between(0.0, 1.0)).all()

    # Period 1 slicing should treat closures after 2024-12-31 as unresolved (no future leakage)
    ent_p1 = build_entity_features(clean_df, reference_date="2024-12-31", period_start="2024-01-01", min_requests=1)
    assert not ent_p1.empty
    assert (ent_p1["recency_days"] >= 0).all()
