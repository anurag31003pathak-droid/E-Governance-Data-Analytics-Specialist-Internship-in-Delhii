"""Phase 6: K-Means behavioral clustering with feature screening, Elbow, and Silhouette selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)

CANDIDATE_FEATURES: List[str] = [
    "frequency",
    "operational_value",
    "mean_recency_days",
    "request_growth_rate",
    "seasonal_demand_cv",
    "tat_to_sla_ratio",
    "sla_breach_rate",
    "pending_request_rate",
    "service_completion_rate",
    "grievance_rate",
    "grievance_closure_rate",
    "digital_channel_share",
]

# Preference priority when resolving collinear pairs (|r| > threshold)
FEATURE_PRIORITY: Dict[str, int] = {
    "frequency": 1,
    "sla_breach_rate": 2,
    "tat_to_sla_ratio": 3,
    "grievance_rate": 4,
    "pending_request_rate": 5,
    "digital_channel_share": 6,
    "request_growth_rate": 7,
    "grievance_closure_rate": 8,
    "mean_recency_days": 9,
    "seasonal_demand_cv": 10,
    "service_completion_rate": 11,
    "operational_value": 12,
}


def screen_features(
    df: pd.DataFrame,
    candidate_cols: List[str] | None = None,
    corr_threshold: float = 0.85,
) -> Tuple[List[str], List[str], pd.DataFrame]:
    """Screen candidate features for skewness (log1p) and multicollinearity."""
    cols = list(candidate_cols or CANDIDATE_FEATURES)
    work = df[cols].copy()

    # Determine skewed positive features for log1p transformation
    log_cols: List[str] = []
    for c in cols:
        if work[c].min() >= 0 and abs(float(work[c].skew())) > 0.75 and c not in {"sla_breach_rate", "digital_channel_share"}:
            log_cols.append(c)
            work[c] = np.log1p(work[c])

    corr = work.corr().abs()
    dropped_reasons: Dict[str, str] = {}
    kept: List[str] = sorted(cols, key=lambda x: FEATURE_PRIORITY.get(x, 99))

    active = list(kept)
    for i, c1 in enumerate(kept):
        if c1 not in active:
            continue
        for c2 in kept[i + 1 :]:
            if c2 not in active:
                continue
            r = float(corr.loc[c1, c2])
            if r >= corr_threshold:
                active.remove(c2)
                dropped_reasons[c2] = f"Dropped (|r|={r:.3f} >= {corr_threshold} with higher-priority {c1})"

    screening_rows = []
    for c in cols:
        screening_rows.append(
            {
                "feature": c,
                "raw_skewness": round(float(df[c].skew()), 3),
                "log1p_applied": c in log_cols,
                "status": "Selected" if c in active else dropped_reasons[c],
            }
        )

    return active, log_cols, pd.DataFrame(screening_rows)


def prepare_scaled_matrix(
    df: pd.DataFrame,
    selected_features: List[str],
    log_cols: List[str],
    scaler: StandardScaler | None = None,
) -> Tuple[np.ndarray, StandardScaler]:
    """Apply log1p transforms and StandardScaler to selected features."""
    X = df[selected_features].copy()
    for c in selected_features:
        if c in log_cols:
            X[c] = np.log1p(np.maximum(X[c], 0.0))
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, scaler


def evaluate_candidate_k(
    X_scaled: np.ndarray,
    k_values: List[int],
    seed: int = 42,
    n_init: int = 20,
    max_iter: int = 500,
    min_cluster_share: float = 0.05,
) -> Tuple[pd.DataFrame, int]:
    """Evaluate Elbow inertia, Silhouette, CH, DB, and min cluster share across k."""
    rows = []
    n_samples = X_scaled.shape[0]
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=seed, n_init=n_init, max_iter=max_iter)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        counts = np.bincount(labels)
        min_share = float(counts.min() / n_samples)
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
                "calinski_harabasz": round(ch, 2),
                "davies_bouldin": round(db, 4),
                "min_cluster_size": int(counts.min()),
                "min_cluster_share": round(min_share, 4),
                "meets_min_share": bool(min_share >= min_cluster_share),
            }
        )

    eval_df = pd.DataFrame(rows)
    # Compute discrete second-difference elbow curvature and Silhouette-to-DB ratio
    inertias = eval_df["inertia"].to_numpy()
    curv = np.zeros(len(inertias), dtype=float)
    for i in range(1, len(inertias) - 1):
        curv[i] = (inertias[i - 1] - inertias[i]) - (inertias[i] - inertias[i + 1])
    eval_df["elbow_gain_drop"] = np.round(curv, 2)
    eval_df["sil_db_ratio"] = np.round(eval_df["silhouette_score"] / eval_df["davies_bouldin"], 4)

    # Objective selection: among k in [3, 6] meeting minimum 5% cluster share,
    # require Silhouette within 98% of max (k>=3) and maximize Silhouette/DB separation + elbow trade-off.
    eligible = eval_df.loc[(eval_df["k"] >= 3) & (eval_df["k"] <= 6) & (eval_df["meets_min_share"])].copy()
    if eligible.empty:
        eligible = eval_df.loc[eval_df["meets_min_share"]].copy()
    if eligible.empty:
        best_k = int(eval_df.sort_values("silhouette_score", ascending=False).iloc[0]["k"])
    else:
        max_sil = float(eligible["silhouette_score"].max())
        near_opt = eligible.loc[eligible["silhouette_score"] >= 0.98 * max_sil].copy()
        # Rank by Davies-Bouldin compactness + elbow inertia reduction
        near_opt["selection_score"] = (
            (near_opt["silhouette_score"] / near_opt["silhouette_score"].max())
            + (near_opt["davies_bouldin"].min() / near_opt["davies_bouldin"])
            + 0.25 * (near_opt["elbow_gain_drop"] / max(float(near_opt["elbow_gain_drop"].max()), 1.0))
        )
        best_k = int(near_opt.sort_values("selection_score", ascending=False).iloc[0]["k"])

    return eval_df, best_k


def assign_cluster_names(df: pd.DataFrame, cluster_col: str = "cluster_id") -> Dict[int, str]:
    """Derive transparent, data-driven business names from actual cluster KPI profiles."""
    prof = df.groupby(cluster_col).agg(
        freq=("frequency", "mean"),
        sla=("sla_breach_rate", "mean"),
        tat_sla=("tat_to_sla_ratio", "mean"),
        griev=("grievance_rate", "mean"),
        griev_close=("grievance_closure_rate", "mean"),
        pend=("pending_request_rate", "mean"),
        growth=("request_growth_rate", "mean"),
        digital=("digital_channel_share", "mean"),
    )

    used_names: set[str] = set()
    mapping: Dict[int, str] = {}

    # Rank clusters by key operational axes to assign non-overlapping descriptive labels
    # 1. Highest SLA breach & TAT-to-SLA ratio -> Bottleneck / Surging SLA-Strained
    bottleneck_id = int(prof["sla"].idxmax())
    if prof.loc[bottleneck_id, "growth"] > prof["growth"].median() * 1.5:
        mapping[bottleneck_id] = "Surging SLA-Strained Queues"
    else:
        mapping[bottleneck_id] = "SLA-Strained Bottleneck Queues"
    used_names.add(mapping[bottleneck_id])

    # 2. Highest digital share & lowest SLA breach among remaining -> High-Volume Digital Leaders
    rem = prof.drop(index=list(mapping.keys()))
    if not rem.empty:
        eff_score = rem["digital"].rank() - rem["sla"].rank() + rem["freq"].rank() * 0.5
        leader_id = int(eff_score.idxmax())
        mapping[leader_id] = "High-Volume Digital Performers"
        used_names.add(mapping[leader_id])

    # 3. Remaining cluster(s): differentiate Low-Digital Counter-Reliant vs Fast-Growing
    rem = prof.drop(index=list(mapping.keys()))
    if not rem.empty:
        if len(rem) == 1:
            cid = int(rem.index[0])
            if prof.loc[cid, "digital"] <= prof["digital"].median():
                mapping[cid] = "Counter-Reliant Moderate Queues"
            else:
                mapping[cid] = "Balanced Core Operations"
            used_names.add(mapping[cid])
        else:
            growth_id = int(rem["growth"].idxmax())
            mapping[growth_id] = "Fast-Growing Capacity Watchlist"
            used_names.add(mapping[growth_id])

    # 4. Lowest frequency / volume among remaining -> Low-Volume Statutory / Counter-Heavy
    rem = prof.drop(index=list(mapping.keys()))
    if not rem.empty:
        low_id = int(rem["freq"].idxmin())
        mapping[low_id] = "Low-Volume Counter-Reliant Queues"
        used_names.add(mapping[low_id])

    # Any additional clusters (if k >= 5)
    fallback_labels = [
        "Moderate-Load Steady Performers",
        "High-Friction Grievance Watch",
        "Seasonal Peak-Sensitive Queues",
        "Specialized Statutory Services",
    ]
    rem = prof.drop(index=list(mapping.keys()))
    for idx, cid in enumerate(rem.index):
        lbl = fallback_labels[idx % len(fallback_labels)]
        mapping[int(cid)] = lbl

    return mapping


def fit_kmeans_pipeline(
    entity_df: pd.DataFrame,
    k_range: List[int] | None = None,
    corr_threshold: float = 0.85,
    min_cluster_share: float = 0.05,
    seed: int = 42,
    n_init: int = 20,
    max_iter: int = 500,
    models_dir: str | Path | None = None,
) -> Dict[str, object]:
    """Screen features, select optimal k, fit K-Means + PCA, and persist artifacts."""
    k_range = k_range or [2, 3, 4, 5, 6, 7, 8]
    selected_features, log_cols, screening_df = screen_features(entity_df, corr_threshold=corr_threshold)
    X_scaled, scaler = prepare_scaled_matrix(entity_df, selected_features, log_cols)

    eval_df, best_k = evaluate_candidate_k(
        X_scaled,
        k_values=k_range,
        seed=seed,
        n_init=n_init,
        max_iter=max_iter,
        min_cluster_share=min_cluster_share,
    )

    final_km = KMeans(n_clusters=best_k, random_state=seed, n_init=n_init, max_iter=max_iter)
    cluster_ids = final_km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=seed)
    pca_coords = pca.fit_transform(X_scaled)

    out_df = entity_df.copy()
    out_df["cluster_id"] = cluster_ids
    out_df["pca_1"] = pca_coords[:, 0]
    out_df["pca_2"] = pca_coords[:, 1]

    name_map = assign_cluster_names(out_df, cluster_col="cluster_id")
    out_df["kmeans_segment"] = out_df["cluster_id"].map(name_map)

    if models_dir is not None:
        mdir = resolve_path(models_dir)
        mdir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, mdir / "scaler.joblib")
        joblib.dump(final_km, mdir / "kmeans_model.joblib")
        joblib.dump(pca, mdir / "pca_model.joblib")
        meta = {
            "selected_features": selected_features,
            "log_cols": log_cols,
            "best_k": int(best_k),
            "cluster_name_map": {str(k): v for k, v in name_map.items()},
            "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        }
        with open(mdir / "clustering_metadata.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

    return {
        "clustered_df": out_df,
        "screening_df": screening_df,
        "eval_df": eval_df,
        "best_k": best_k,
        "selected_features": selected_features,
        "log_cols": log_cols,
        "scaler": scaler,
        "kmeans_model": final_km,
        "pca_model": pca,
        "X_scaled": X_scaled,
        "name_map": name_map,
    }


def run_kmeans_pipeline(cfg: Dict[str, object] | None = None) -> Dict[str, object]:
    """Run K-Means clustering on entity features and save outputs."""
    cfg = cfg or load_config()
    rfm_path = resolve_path("data/processed/entity_rfm_segmented.parquet")
    ent_path = rfm_path if rfm_path.exists() else resolve_path(cfg["data"]["entity_features_path"])
    tables_dir = resolve_path(cfg["outputs"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(ent_path)
    res = fit_kmeans_pipeline(
        entity_df=df,
        k_range=[int(k) for k in cfg["clustering"]["candidate_k_range"]],
        corr_threshold=float(cfg["clustering"]["correlation_threshold"]),
        min_cluster_share=float(cfg["clustering"]["min_cluster_share"]),
        seed=int(cfg["project"]["random_seed"]),
        n_init=int(cfg["clustering"]["n_init"]),
        max_iter=int(cfg["clustering"]["max_iter"]),
        models_dir=cfg["outputs"]["models_dir"],
    )

    clustered_df = res["clustered_df"]
    clustered_df.to_parquet(resolve_path("data/processed/entity_segmented_final.parquet"), index=False)
    res["screening_df"].to_csv(tables_dir / "kmeans_feature_selection.csv", index=False)
    res["eval_df"].to_csv(tables_dir / "kmeans_k_evaluation.csv", index=False)

    logger.info(
        "K-Means clustering complete: best_k=%d, silhouette=%.4f, pca_var=%.2f%%",
        res["best_k"],
        float(res["eval_df"].loc[res["eval_df"]["k"] == res["best_k"], "silhouette_score"].iloc[0]),
        sum(res["pca_model"].explained_variance_ratio_) * 100,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run K-Means clustering pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    run_kmeans_pipeline(load_config(args.config))


if __name__ == "__main__":
    main()
