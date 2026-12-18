"""Unit tests for segment profiling and business recommendations."""

from src.data.generate_dataset import generate_synthetic_dataset
from src.preprocessing.clean_data import clean_service_requests
from src.features.engineer_features import build_entity_features
from src.segmentation.kmeans_clustering import fit_kmeans_pipeline
from src.evaluation.segment_profiling import build_business_recommendations, build_segment_profiles


def test_segment_profiles_and_recommendations_schema():
    raw = generate_synthetic_dataset(n_records=20000, seed=42)
    clean_df, _, _ = clean_service_requests(raw)
    ent = build_entity_features(clean_df, reference_date="2025-12-31", period_start="2024-01-01", min_requests=5)
    res = fit_kmeans_pipeline(ent, k_range=[2, 3, 4], seed=42)

    prof = build_segment_profiles(res["clustered_df"])
    assert len(prof) == res["best_k"]
    assert round(float(prof["pct_total_entities"].sum()), 1) == 100.0
    assert round(float(prof["pct_total_volume"].sum()), 1) == 100.0

    recs = build_business_recommendations(prof)
    assert len(recs) == len(prof)
    assert recs["measurable_kpi"].notna().all()
    assert recs["target_improvement"].notna().all()
