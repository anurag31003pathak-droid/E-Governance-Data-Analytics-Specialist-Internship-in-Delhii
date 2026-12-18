"""Unit tests for K-Means feature screening, k evaluation, and clustering."""

from src.data.generate_dataset import generate_synthetic_dataset
from src.preprocessing.clean_data import clean_service_requests
from src.features.engineer_features import build_entity_features
from src.segmentation.kmeans_clustering import fit_kmeans_pipeline


def test_kmeans_clustering_outputs_and_constraints():
    raw = generate_synthetic_dataset(n_records=20000, seed=42)
    clean_df, _, _ = clean_service_requests(raw)
    ent = build_entity_features(clean_df, reference_date="2025-12-31", period_start="2024-01-01", min_requests=5)

    res = fit_kmeans_pipeline(ent, k_range=[2, 3, 4, 5], seed=42, min_cluster_share=0.05)
    clustered = res["clustered_df"]
    assert res["best_k"] >= 3
    assert "cluster_id" in clustered.columns
    assert "kmeans_segment" in clustered.columns
    assert "pca_1" in clustered.columns and "pca_2" in clustered.columns
    min_share = clustered["cluster_id"].value_counts(normalize=True).min()
    assert min_share >= 0.05
