"""Unit tests for model comparison, Holm-Bonferroni correction, and effect sizes."""

from src.data.generate_dataset import generate_synthetic_dataset
from src.preprocessing.clean_data import clean_service_requests
from src.features.engineer_features import build_entity_features
from src.segmentation.rfm_segmentation import compute_rfm_segmentation
from src.segmentation.kmeans_clustering import fit_kmeans_pipeline
from src.evaluation.model_comparison import compare_segmentation_models


def test_model_comparison_multiple_testing_and_effect_sizes():
    raw = generate_synthetic_dataset(n_records=20000, seed=42)
    clean_df, _, _ = clean_service_requests(raw)
    ent = build_entity_features(clean_df, reference_date="2025-12-31", period_start="2024-01-01", min_requests=5)
    rfm_df = compute_rfm_segmentation(ent)
    km_res = fit_kmeans_pipeline(rfm_df, k_range=[2, 3, 4], seed=42)

    comp = compare_segmentation_models(km_res["clustered_df"], rfm_stability_pct=67.0, kmeans_stability_pct=87.0)
    tests_df = comp["kpi_separation_tests"]

    assert {"anova_p_holm", "kruskal_p_holm", "eta_squared", "epsilon_squared"}.issubset(set(tests_df.columns))
    assert (tests_df["anova_p_holm"] >= tests_df["anova_p"]).all()
    assert (tests_df["kruskal_p_holm"] >= tests_df["kruskal_p"]).all()
    assert (tests_df["eta_squared"].between(0.0, 1.0)).all()
    assert (tests_df["epsilon_squared"].between(0.0, 1.0)).all()
