"""Phase 7: Objective comparison of RFM-style segmentation vs. K-Means clustering."""

from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.segmentation.kmeans_clustering import prepare_scaled_matrix, screen_features
from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)

EVAL_KPIS: List[str] = [
    "frequency",
    "operational_value",
    "avg_turnaround_time",
    "tat_to_sla_ratio",
    "sla_breach_rate",
    "pending_request_rate",
    "grievance_rate",
    "grievance_closure_rate",
    "request_growth_rate",
    "digital_channel_share",
]


def _holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Apply step-down Holm-Bonferroni multiple-testing correction."""
    n = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (n - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _kpi_separation_tests(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Run one-way ANOVA, Kruskal-Wallis, effect sizes, and Holm-Bonferroni correction."""
    rows = []
    groups_idx = [grp.index for _, grp in df.groupby(label_col)]
    k = len(groups_idx)
    for kpi in EVAL_KPIS:
        samples = [df.loc[idx, kpi].dropna().to_numpy() for idx in groups_idx]
        n_total = sum(len(s) for s in samples)
        f_stat, p_anova = stats.f_oneway(*samples)
        h_stat, p_kruskal = stats.kruskal(*samples)

        # Effect sizes: ANOVA eta-squared and Kruskal-Wallis epsilon-squared
        eta_sq = float((f_stat * (k - 1)) / (f_stat * (k - 1) + max(n_total - k, 1)))
        eps_sq = float(max(0.0, (h_stat - k + 1) / max(n_total - k, 1)))

        seg_means = df.groupby(label_col)[kpi].mean()
        rows.append(
            {
                "approach": label_col,
                "kpi": kpi,
                "sample_n": n_total,
                "anova_f": round(float(f_stat), 3),
                "anova_p": float(p_anova),
                "eta_squared": round(eta_sq, 4),
                "kruskal_h": round(float(h_stat), 3),
                "kruskal_p": float(p_kruskal),
                "epsilon_squared": round(eps_sq, 4),
                "min_seg_mean": round(float(seg_means.min()), 4),
                "max_seg_mean": round(float(seg_means.max()), 4),
                "inter_segment_spread": round(float(seg_means.max() - seg_means.min()), 4),
            }
        )
    res = pd.DataFrame(rows)
    res["anova_p_holm"] = _holm_bonferroni(res["anova_p"].to_numpy())
    res["kruskal_p_holm"] = _holm_bonferroni(res["kruskal_p"].to_numpy())
    res["significant_p01"] = (res["anova_p_holm"] < 0.01) & (res["kruskal_p_holm"] < 0.01)
    return res


def compare_segmentation_models(
    df: pd.DataFrame,
    corr_threshold: float = 0.85,
    min_cluster_share: float = 0.05,
    rfm_stability_pct: float | None = None,
    kmeans_stability_pct: float | None = None,
) -> Dict[str, pd.DataFrame]:
    """Compare RFM and K-Means on separation, balance, KPI differentiation, and criteria."""
    selected_features, log_cols, _ = screen_features(df, corr_threshold=corr_threshold)
    X_scaled, _ = prepare_scaled_matrix(df, selected_features, log_cols)

    rfm_tests = _kpi_separation_tests(df, "rfm_segment")
    km_tests = _kpi_separation_tests(df, "kmeans_segment")
    kpi_tests = pd.concat([rfm_tests, km_tests], ignore_index=True)

    summary_rows = []
    for label_col, display_name, stab in [
        ("rfm_segment", "RFM-Style Rule Segmentation", rfm_stability_pct),
        ("kmeans_segment", "K-Means Behavioral Clustering", kmeans_stability_pct),
    ]:
        codes, _ = pd.factorize(df[label_col])
        counts = df[label_col].value_counts()
        min_share = float(counts.min() / len(df))
        sil = float(silhouette_score(X_scaled, codes))
        db = float(davies_bouldin_score(X_scaled, codes))
        ch = float(calinski_harabasz_score(X_scaled, codes))
        sig_kpis = int(kpi_tests.loc[(kpi_tests["approach"] == label_col) & (kpi_tests["significant_p01"])].shape[0])
        sla_spread = float(df.groupby(label_col)["sla_breach_rate"].mean().pipe(lambda s: s.max() - s.min()))
        griev_spread = float(df.groupby(label_col)["grievance_rate"].mean().pipe(lambda s: s.max() - s.min()))

        summary_rows.append(
            {
                "model": display_name,
                "n_segments": int(counts.shape[0]),
                "min_segment_size": int(counts.min()),
                "min_segment_share_pct": round(100.0 * min_share, 2),
                "meets_5pct_rule": bool(min_share >= min_cluster_share),
                "silhouette_in_feature_space": round(sil, 4),
                "davies_bouldin_index": round(db, 4),
                "calinski_harabasz_index": round(ch, 2),
                "significant_kpis_p01": sig_kpis,
                "meets_3kpi_rule": bool(sig_kpis >= 3),
                "sla_breach_spread": round(sla_spread, 4),
                "grievance_rate_spread": round(griev_spread, 4),
                "cross_period_retention_pct": round(stab, 2) if stab is not None else np.nan,
            }
        )

    comparison_df = pd.DataFrame(summary_rows)
    return {"comparison_summary": comparison_df, "kpi_separation_tests": kpi_tests}


def run_model_comparison(cfg: Dict[str, object] | None = None) -> Dict[str, pd.DataFrame]:
    """Run comparison on final segmented dataset and save tables."""
    cfg = cfg or load_config()
    seg_path = resolve_path("data/processed/entity_segmented_final.parquet")
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(seg_path)
    stab_summary_path = tables_dir / "stability_overall_summary.csv"
    rfm_stab = km_stab = None
    if stab_summary_path.exists():
        st = pd.read_csv(stab_summary_path)
        if "RFM-Style Rule Segmentation" in st["model"].values:
            rfm_stab = float(st.loc[st["model"] == "RFM-Style Rule Segmentation", "retention_pct"].iloc[0])
        if "K-Means Behavioral Clustering" in st["model"].values:
            km_stab = float(st.loc[st["model"] == "K-Means Behavioral Clustering", "retention_pct"].iloc[0])

    res = compare_segmentation_models(
        df,
        corr_threshold=float(cfg["clustering"]["correlation_threshold"]),
        min_cluster_share=float(cfg["clustering"]["min_cluster_share"]),
        rfm_stability_pct=rfm_stab,
        kmeans_stability_pct=km_stab,
    )
    res["comparison_summary"].to_csv(tables_dir / "model_comparison_summary.csv", index=False)
    res["kpi_separation_tests"].to_csv(tables_dir / "kpi_separation_tests.csv", index=False)
    logger.info("Saved model comparison tables to %s", tables_dir)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RFM and K-Means segmentation.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    run_model_comparison(load_config(args.config))


if __name__ == "__main__":
    main()
