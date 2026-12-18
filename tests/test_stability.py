"""Unit tests for Hungarian cluster alignment and cross-period stability calculations."""

import numpy as np
import pandas as pd
from src.evaluation.stability_analysis import align_clusters_hungarian, compute_migration_metrics


def test_hungarian_alignment_and_migration_counts():
    c1 = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]])
    # Permuted centroids in Period 2 (cluster 0->2, 1->0, 2->1)
    c2 = np.array([[5.1, 4.9], [9.8, 0.2], [0.1, -0.1]])
    mapping = align_clusters_hungarian(c1, c2)
    assert mapping == {0: 1, 1: 2, 2: 0}

    df = pd.DataFrame(
        {
            "entity_id": ["E1", "E2", "E3", "E4"],
            "seg_p1": ["A", "A", "B", "B"],
            "seg_p2": ["A", "B", "B", "B"],
        }
    )
    mat, per_seg, overall = compute_migration_metrics(df, "seg_p1", "seg_p2", "TestModel")
    assert overall["retained_entities"] == 3
    assert overall["migrated_entities"] == 1
    assert overall["retention_pct"] == 75.0
    assert overall["migration_pct"] == 25.0
    assert mat.loc["A", "B"] == 1
    assert len(per_seg) == 2
