"""Master end-to-end pipeline runner: raw data generation -> final charts & tables."""

from __future__ import annotations

import argparse

from src.analysis.run_eda import run_eda_pipeline
from src.data.generate_dataset import generate_synthetic_dataset
from src.evaluation.model_comparison import run_model_comparison
from src.evaluation.segment_profiling import run_profiling_and_recommendations
from src.evaluation.stability_analysis import run_stability_analysis
from src.features.engineer_features import run_feature_engineering
from src.preprocessing.clean_data import run_preprocessing_pipeline
from src.segmentation.kmeans_clustering import run_kmeans_pipeline
from src.segmentation.rfm_segmentation import run_rfm_pipeline
from src.utils.config import get_logger, load_config
from src.visualization.segmentation_plots import generate_segmentation_charts
from scripts.generate_word_report import generate_word_report
from scripts.generate_presentation import generate_presentation

logger = get_logger(__name__)


def run_all(config_path: str | None = None, skip_data_gen: bool = False) -> None:
    """Execute every analytical phase sequentially."""
    cfg = load_config(config_path)

    if not skip_data_gen:
        logger.info("=== PHASE 1: Synthetic Dataset Generation ===")
        generate_synthetic_dataset(
            n_records=int(cfg["data"]["n_records"]),
            seed=int(cfg["project"]["random_seed"]),
            raw_output_path=cfg["data"]["raw_path"],
            sample_csv_path=cfg["data"]["raw_sample_csv_path"],
        )

    logger.info("=== PHASE 2: Data Cleaning & Preprocessing ===")
    run_preprocessing_pipeline(cfg)

    logger.info("=== PHASE 3: Feature Engineering ===")
    run_feature_engineering(cfg)

    logger.info("=== PHASE 4: Exploratory Data Analysis ===")
    run_eda_pipeline(cfg)

    logger.info("=== PHASE 5: RFM-Style Segmentation ===")
    run_rfm_pipeline(cfg)

    logger.info("=== PHASE 6: K-Means Behavioral Clustering ===")
    run_kmeans_pipeline(cfg)

    logger.info("=== PHASE 7-10: Stability, Model Comparison, Profiling & Recommendations ===")
    run_stability_analysis(cfg)
    run_model_comparison(cfg)
    run_profiling_and_recommendations(cfg)

    logger.info("=== Generating Segmentation & Stability Charts ===")
    generate_segmentation_charts(cfg)

    logger.info("=== PHASE 12-13: Generating Word Report & PowerPoint Presentation ===")
    generate_word_report(cfg)
    generate_presentation(cfg)

    logger.info("Full pipeline execution completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Citizen Service Segmentation pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--skip-data-gen", action="store_true", help="Skip dataset generation if raw parquet exists")
    args = parser.parse_args()
    run_all(config_path=args.config, skip_data_gen=args.skip_data_gen)


if __name__ == "__main__":
    main()
