"""Unit tests for deterministic RFM-style segmentation."""

import pandas as pd
from src.data.generate_dataset import generate_synthetic_dataset
from src.preprocessing.clean_data import clean_service_requests
from src.features.engineer_features import build_entity_features
from src.segmentation.rfm_segmentation import compute_rfm_segmentation


def test_rfm_scoring_deterministic_and_bounded():
    raw = generate_synthetic_dataset(n_records=12000, seed=42)
    clean_df, _, _ = clean_service_requests(raw)
    ent = build_entity_features(clean_df, reference_date="2025-12-31", period_start="2024-01-01", min_requests=1)

    rfm1 = compute_rfm_segmentation(ent)
    rfm2 = compute_rfm_segmentation(ent)
    pd.testing.assert_frame_equal(rfm1, rfm2)

    assert rfm1["r_score"].between(1, 5).all()
    assert rfm1["f_score"].between(1, 5).all()
    assert rfm1["v_score"].between(1, 5).all()
    assert rfm1["rfm_segment"].isna().sum() == 0
