"""Comprehensive tests for all 6 Unsupervised Clustering analyses in `jasp_machine_learning`."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
from jasp import LocalDiskCas
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    run,
)

from jasp_machine_learning import MODULE
from jasp_machine_learning.clustering import (
    ml_clustering_density_based,
    ml_clustering_fuzzy_c_means,
    ml_clustering_hierarchical,
    ml_clustering_kmeans,
    ml_clustering_model_based,
    ml_clustering_random_forest,
)

ALL_CLUSTERING_ANALYSES = [
    ("mlClusteringDensityBased", ml_clustering_density_based),
    ("mlClusteringFuzzyCMeans", ml_clustering_fuzzy_c_means),
    ("mlClusteringHierarchical", ml_clustering_hierarchical),
    ("mlClusteringModelBased", ml_clustering_model_based),
    ("mlClusteringKMeans", ml_clustering_kmeans),
    ("mlClusteringRandomForest", ml_clustering_random_forest),
]


# ---------------------------------------------------------------------------
# Synthetic & Realistic Fixtures
# ---------------------------------------------------------------------------


def _make_three_cluster_df(
    n_per_cluster: int = 30,
    *,
    seed: int = 123,
    add_outliers: int = 0,
    add_missing: bool = False,
) -> pl.DataFrame:
    """Well-separated 3-cluster 4D dataset (Iris-like structure) for fast, deterministic tests."""
    rng = np.random.default_rng(seed)
    c1 = rng.normal(loc=[-4.0, -3.5, -3.0, -2.5], scale=0.45, size=(n_per_cluster, 4))
    c2 = rng.normal(loc=[0.0, 4.0, 0.5, 3.5], scale=0.45, size=(n_per_cluster, 4))
    c3 = rng.normal(loc=[4.5, -1.0, 4.0, -3.0], scale=0.45, size=(n_per_cluster, 4))
    parts = [c1, c2, c3]
    if add_outliers > 0:
        out = np.array(
            [[18.0 + 3.0 * i, -18.0 - 2.0 * i, 15.0 + 2.0 * i, 14.0] for i in range(add_outliers)],
            dtype=np.float64,
        )
        parts.append(out)
    X = np.vstack(parts)
    cols: dict[str, list[float | None]] = {
        "x1": X[:, 0].tolist(),
        "x2": X[:, 1].tolist(),
        "x3": X[:, 2].tolist(),
        "x4": X[:, 3].tolist(),
    }
    if add_missing:
        cols["x1"][0] = None
        cols["x3"][5] = None
    return pl.DataFrame(cols)


def _make_unicode_df() -> pl.DataFrame:
    """Dataset with spaces, parentheses, and Unicode column names for D11 token testing."""
    base = _make_three_cluster_df(n_per_cluster=18, seed=77)
    return base.rename(
        {
            "x1": "Sepal Length (cm)",
            "x2": "Petal Width — α",
            "x3": "Leaf Score 1",
            "x4": "Stem Height (μm)",
        }
    )


# ---------------------------------------------------------------------------
# 1. Empty / Unready Input & Edge-Case Guards (All 6 Analyses)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn", ALL_CLUSTERING_ANALYSES)
def test_empty_and_single_feature_unready(name: str, fn: Any) -> None:
    df = _make_three_cluster_df(n_per_cluster=10)
    for preds in ([], ["x1"]):
        res = run(fn, df, {"predictors": preds})
        assert_valid_document(res.document)
        tbl = res.table("model_summary")
        assert tbl.rows == []
        fn_texts = [f.text for f in tbl.footnotes]
        assert any("Please provide at least 2 features." in t for t in fn_texts), (
            f"{name} missing unready footnote for predictors={preds}: {fn_texts}"
        )


@pytest.mark.parametrize("name,fn", ALL_CLUSTERING_ANALYSES)
def test_too_few_complete_rows_graceful(name: str, fn: Any) -> None:
    df = pl.DataFrame({"x1": [1.0, 2.0, None], "x2": [3.0, 4.0, 5.0]})
    res = run(fn, df, {"predictors": ["x1", "x2"]})
    assert_valid_document(res.document)
    tbl = res.table("model_summary")
    assert tbl.rows == []
    assert len(tbl.footnotes) >= 1


# ---------------------------------------------------------------------------
# 2. K-Means / K-Medians / K-Medoids (PAM & CLARA)
# ---------------------------------------------------------------------------


def test_kmeans_optimized_and_manual_and_all_variants() -> None:
    df = _make_three_cluster_df(n_per_cluster=25, seed=10)
    preds = ["x1", "x2", "x3", "x4"]

    # Default optimized BIC should recover K=3 with high R^2 & Silhouette
    res_opt = run(
        ml_clustering_kmeans,
        df,
        {
            "predictors": preds,
            "modelOptimization": "optimized",
            "modelOptimizationMethod": "bic",
            "maxNumberOfClusters": 6,
            "setSeed": True,
            "seed": 42,
            "tableClusterInformation": True,
            "tableClusterInformationWithinSumOfSquares": True,
            "tableClusterInformationSilhouetteScore": True,
            "tableClusterInformationCentroids": True,
            "tableClusterInformationBetweenSumOfSquares": True,
            "tableClusterInformationTotalSumOfSquares": True,
            "validationMeasures": True,
            "tableClusterMeans": True,
            "elbowMethodPlot": True,
        },
    )
    summary = res_opt.table("model_summary").rows[0]
    assert summary["clusters"] == 3
    assert summary["n"] == 75
    assert 0.85 < summary["r_squared"] <= 1.0
    assert summary["silhouette"] > 0.65
    assert summary["aic"] > 0 and summary["bic"] > summary["aic"]

    # Cluster information with centroids + BSS/TSS footnotes
    cinfo = res_opt.table("cluster_information")
    assert len(cinfo.rows) == 3
    assert sum(r["size"] for r in cinfo.rows) == 75
    assert math.isclose(sum(r["explained_prop"] for r in cinfo.rows), 1.0, rel_tol=1e-6)
    col_keys = [c.key for c in cinfo.columns]
    for j in range(4):
        assert f"center_{j}" in col_keys
    fn_text = " ".join(f.text for f in cinfo.footnotes)
    assert "Between Sum of Squares" in fn_text
    assert "Total Sum of Squares" in fn_text

    # Evaluation metrics table
    vm = {r["metric"]: r["value"] for r in res_opt.table("validation_measures").rows}
    assert set(vm.keys()) == {
        "Maximum diameter",
        "Minimum separation",
        "Pearson's γ",
        "Dunn index",
        "Entropy",
        "Calinski-Harabasz index",
    }
    assert vm["Maximum diameter"] > 0
    assert vm["Minimum separation"] > 0
    assert math.isclose(
        vm["Dunn index"], vm["Minimum separation"] / vm["Maximum diameter"], rel_tol=1e-6
    )
    assert vm["Pearson's γ"] > 0.7
    assert math.isclose(vm["Entropy"], math.log(3.0), rel_tol=0.05)
    assert vm["Calinski-Harabasz index"] > 50.0

    # Cluster means table (Mean + SD for each feature)
    cm = res_opt.table("table_cluster_means")
    assert len(cm.rows) == 3
    for j in range(4):
        assert f"mean_{j}" in cm.rows[0]
        assert f"sd_{j}" in cm.rows[0]
        assert cm.rows[0][f"sd_{j}"] > 0

    # Elbow plot emitted
    assert "elbow_method_plot" in res_opt.node_ids

    # Manual fixed K=4 with MacQueen (elkan) & AIC/Silhouette optimization check
    res_man = run(
        ml_clustering_kmeans,
        df,
        {
            "predictors": preds,
            "modelOptimization": "manual",
            "manualNumberOfClusters": 4,
            "centers": "means",
            "algorithm": "MacQueen",
            "noOfRandomSets": 10,
            "setSeed": True,
            "seed": 7,
        },
    )
    assert res_man.table("model_summary").rows[0]["clusters"] == 4
    assert "elbow_method_plot" not in res_man.node_ids

    # K-Medians (vectorized L1)
    res_med = run(
        ml_clustering_kmeans,
        df,
        {
            "predictors": preds,
            "centers": "medians",
            "modelOptimization": "manual",
            "manualNumberOfClusters": 3,
            "maxNumberIterations": 30,
            "noOfRandomSets": 5,
            "tableClusterInformationCentroids": True,
            "setSeed": True,
            "seed": 11,
        },
    )
    assert "K-Medians" in (res_med.table("model_summary").title or "")
    assert res_med.table("model_summary").rows[0]["r_squared"] > 0.85

    # K-Medoids PAM (Manhattan)
    res_pam = run(
        ml_clustering_kmeans,
        df,
        {
            "predictors": preds,
            "centers": "medoids",
            "algorithm": "pam",
            "distance": "manhattan",
            "modelOptimization": "optimized",
            "modelOptimizationMethod": "silhouette",
            "maxNumberOfClusters": 5,
            "noOfRandomSets": 3,
            "tableClusterInformationCentroids": True,
            "setSeed": True,
            "seed": 12,
        },
    )
    assert "K-Medoids" in (res_pam.table("model_summary").title or "")
    assert res_pam.table("model_summary").rows[0]["clusters"] == 3
    assert res_pam.table("model_summary").rows[0]["silhouette"] > 0.65

    # K-Medoids CLARA (Euclidean)
    res_clara = run(
        ml_clustering_kmeans,
        df,
        {
            "predictors": preds,
            "centers": "medoids",
            "algorithm": "clara",
            "distance": "euclidean",
            "modelOptimization": "manual",
            "manualNumberOfClusters": 3,
            "maxNumberIterations": 8,
            "setSeed": True,
            "seed": 13,
        },
    )
    assert res_clara.table("model_summary").rows[0]["clusters"] == 3
    assert res_clara.table("model_summary").rows[0]["r_squared"] > 0.80


# ---------------------------------------------------------------------------
# 3. Density-Based Clustering (DBSCAN + Noise + 0/1 Cluster Footnotes + K-Distance)
# ---------------------------------------------------------------------------


def test_dbscan_clusters_noise_kdist_and_edge_cases() -> None:
    df_noise = _make_three_cluster_df(n_per_cluster=20, seed=21, add_outliers=4)
    preds = ["x1", "x2", "x3", "x4"]

    # Normal Euclidean DBSCAN finding 3 clusters + noise points
    res = run(
        ml_clustering_density_based,
        df_noise,
        {
            "predictors": preds,
            "epsilonNeighborhoodSize": 0.9,
            "minCorePoints": 4,
            "distance": "normalDensities",
            "kDistancePlot": True,
            "tableClusterInformation": True,
            "tableClusterInformationSilhouetteScore": True,
            "validationMeasures": True,
            "tableClusterMeans": True,
            "addPredictions": True,
            "predictionsColumn": "db_cluster",
        },
    )
    s = res.table("model_summary").rows[0]
    assert s["clusters"] == 3
    assert s["n"] == 64
    assert s["r_squared"] > 0.85

    # Cluster info includes Noisepoints row
    cinfo_rows = res.table("cluster_information").rows
    cluster_names = [r["cluster"] for r in cinfo_rows]
    assert cluster_names[0] == "Noisepoints"
    assert cinfo_rows[0]["size"] >= 4
    assert cinfo_rows[0]["within_ss"] == 0.0
    assert cinfo_rows[0]["silhouette"] == 0.0
    assert sum(r["size"] for r in cinfo_rows) == 64

    # Predictions output column includes Noisepoints level
    pred_col = res.output_column("predictions")
    assert len(pred_col) == 64
    assert "Noisepoints" in set(pred_col.to_list())

    # K-distance plot rendered with reference lines
    kd_node = res.plot("k_distance_plot")
    assert "layer" in kd_node.spec

    # 0 clusters (all noise): tiny epsilon
    res_zero = run(
        ml_clustering_density_based,
        df_noise,
        {
            "predictors": preds,
            "epsilonNeighborhoodSize": 0.01,
            "minCorePoints": 10,
            "validationMeasures": True,
            "tableClusterMeans": True,
        },
    )
    assert res_zero.table("model_summary").rows[0]["clusters"] == 0
    fn_zero = " ".join(f.text for f in res_zero.table("model_summary").footnotes)
    assert "0 clusters" in fn_zero
    assert res_zero.table("cluster_information").rows[0]["cluster"] == "Noisepoints"
    assert all(r["value"] is None for r in res_zero.table("validation_measures").rows)

    # 1 cluster and no noise: huge epsilon
    res_one = run(
        ml_clustering_density_based,
        df_noise,
        {
            "predictors": preds,
            "epsilonNeighborhoodSize": 100.0,
            "minCorePoints": 2,
            "validationMeasures": True,
        },
    )
    assert res_one.table("model_summary").rows[0]["clusters"] == 1
    fn_one = " ".join(f.text for f in res_one.table("model_summary").footnotes)
    assert "1 cluster" in fn_one

    # Correlated densities distance mode
    res_corr = run(
        ml_clustering_density_based,
        df_noise,
        {
            "predictors": preds,
            "epsilonNeighborhoodSize": 0.3,
            "minCorePoints": 4,
            "distance": "correlatedDensities",
            "kDistancePlot": True,
        },
    )
    assert_valid_document(res_corr.document)
    assert "k_distance_plot" in res_corr.node_ids


# ---------------------------------------------------------------------------
# 4. Fuzzy C-Means (Vectorized Bezdek + Soft Memberships + Crisp Edge Case)
# ---------------------------------------------------------------------------


def test_fuzzy_cmeans_optimized_manual_soft_memberships() -> None:
    df = _make_three_cluster_df(n_per_cluster=22, seed=31)
    preds = ["x1", "x2", "x3", "x4"]

    res = run(
        ml_clustering_fuzzy_c_means,
        df,
        {
            "predictors": preds,
            "modelOptimization": "optimized",
            "modelOptimizationMethod": "bic",
            "maxNumberOfClusters": 5,
            "fuzzinessParameter": 2.0,
            "maxNumberIterations": 50,
            "setSeed": True,
            "seed": 19,
            "tableClusterInformation": True,
            "tableClusterInformationCentroids": True,
            "tableClusterInformationSilhouetteScore": True,
            "elbowMethodPlot": True,
            "addPredictions": True,
            "predictionsColumn": "fcm_cl",
            "addSoftMemberships": True,
            "softMembershipsColumn": "fcm_u",
        },
    )
    s = res.table("model_summary").rows[0]
    assert s["clusters"] == 3
    assert s["r_squared"] > 0.85
    assert s["silhouette"] > 0.65

    # Centroids included in Cluster Information
    cinfo_cols = [c.key for c in res.table("cluster_information").columns]
    assert "center_0" in cinfo_cols and "center_3" in cinfo_cols

    # Soft memberships sum to 1 for every observation and lie in [0, 1]
    u_cols = [res.output_column(f"soft_membership_{k}").to_numpy() for k in range(1, 4)]
    U = np.column_stack(u_cols)
    assert U.shape == (66, 3)
    assert np.all(U >= -1e-9) and np.all(U <= 1.0 + 1e-9)
    assert np.allclose(np.sum(U, axis=1), 1.0, atol=1e-6)

    # Crisp edge case m = 1.0 in manual mode (must not divide by zero!)
    res_crisp = run(
        ml_clustering_fuzzy_c_means,
        df,
        {
            "predictors": preds,
            "modelOptimization": "manual",
            "manualNumberOfClusters": 3,
            "fuzzinessParameter": 1.0,
            "setSeed": True,
            "seed": 5,
            "addSoftMemberships": True,
            "softMembershipsColumn": "crisp_u",
        },
    )
    assert res_crisp.table("model_summary").rows[0]["clusters"] == 3
    U_crisp = np.column_stack(
        [res_crisp.output_column(f"soft_membership_{k}").to_numpy() for k in range(1, 4)]
    )
    assert np.allclose(np.sum(U_crisp, axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Hierarchical Clustering (Multiple Linkages, Distances, Dendrogram)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "linkage_name,dist_name",
    [
        ("wardD2", "euclidean"),
        ("average", "euclidean"),
        ("complete", "euclidean"),
        ("single", "euclidean"),
        ("mcquitty", "euclidean"),
        ("centroid", "euclidean"),
        ("median", "euclidean"),
        ("average", "pearsonCorrelation"),
    ],
)
def test_hierarchical_linkages_and_dendrogram(linkage_name: str, dist_name: str) -> None:
    df = _make_three_cluster_df(n_per_cluster=15, seed=41)
    res = run(
        ml_clustering_hierarchical,
        df,
        {
            "predictors": ["x1", "x2", "x3", "x4"],
            "modelOptimization": "manual",
            "manualNumberOfClusters": 3,
            "linkage": linkage_name,
            "distance": dist_name,
            "dendrogram": linkage_name == "wardD2",
        },
    )
    s = res.table("model_summary").rows[0]
    assert s["clusters"] == 3
    assert s["n"] == 45
    if dist_name == "euclidean":
        assert s["r_squared"] > 0.85
    if linkage_name == "wardD2":
        assert "dendrogram" in res.node_ids


def test_hierarchical_optimized_aic_bic_silhouette() -> None:
    df = _make_three_cluster_df(n_per_cluster=20, seed=42)
    for crit in ("aic", "bic", "silhouette"):
        res = run(
            ml_clustering_hierarchical,
            df,
            {
                "predictors": ["x1", "x2", "x3", "x4"],
                "modelOptimization": "optimized",
                "modelOptimizationMethod": crit,
                "maxNumberOfClusters": 6,
                "linkage": "wardD2",
                "elbowMethodPlot": True,
                "dendrogram": True,
            },
        )
        assert res.table("model_summary").rows[0]["clusters"] == 3
        assert "elbow_method_plot" in res.node_ids
        assert "dendrogram" in res.node_ids


# ---------------------------------------------------------------------------
# 6. Model-Based Clustering (Auto + Explicit mclust Codes + Parameters + Posteriors)
# ---------------------------------------------------------------------------


def test_model_based_auto_explicit_parameters_and_posteriors() -> None:
    df = _make_three_cluster_df(n_per_cluster=25, seed=51)
    preds = ["x1", "x2", "x3", "x4"]

    # Auto covariance + optimized BIC + parameter tables + soft memberships
    res = run(
        ml_clustering_model_based,
        df,
        {
            "predictors": preds,
            "modelName": "auto",
            "modelOptimization": "optimized",
            "modelOptimizationMethod": "bic",
            "maxNumberOfClusters": 5,
            "maxNumberIterations": 50,
            "tableModelParameters": True,
            "setSeed": True,
            "seed": 9,
            "addSoftMemberships": True,
            "softMembershipsColumn": "gmm_post",
            "elbowMethodPlot": True,
        },
    )
    s = res.table("model_summary").rows[0]
    assert s["clusters"] == 3
    assert s["r_squared"] > 0.85
    fn_text = " ".join(f.text for f in res.table("model_summary").footnotes)
    assert "covariance type" in fn_text.lower()

    # Parameter tables (inside Estimated Model Parameters section)
    mix_tbl = res.table("model_parameters_mixing")
    assert len(mix_tbl.rows) == 3
    assert math.isclose(sum(r["prob"] for r in mix_tbl.rows), 1.0, rel_tol=1e-5)

    means_tbl = res.table("model_parameters_means")
    vars_tbl = res.table("model_parameters_variances")
    assert len(means_tbl.rows) == 3
    assert len(vars_tbl.rows) == 3
    assert all(r["f_0"] > 0 for r in vars_tbl.rows)

    # Posterior probabilities sum to 1
    P = np.column_stack(
        [res.output_column(f"soft_membership_{k}").to_numpy() for k in range(1, 4)]
    )
    assert P.shape == (75, 3)
    assert np.allclose(np.sum(P, axis=1), 1.0, atol=1e-6)

    # Explicit mclust model codes mapping cleanly to spherical/diag/tied/full
    for code in ("EII", "VVI", "EEE", "VVV"):
        res_m = run(
            ml_clustering_model_based,
            df,
            {
                "predictors": preds,
                "modelName": code,
                "modelOptimization": "manual",
                "manualNumberOfClusters": 3,
                "tableModelParameters": True,
                "setSeed": True,
                "seed": 9,
            },
        )
        assert res_m.table("model_summary").rows[0]["clusters"] == 3
        assert len(res_m.table("model_parameters_mixing").rows) == 3


# ---------------------------------------------------------------------------
# 7. Random Forest Clustering (Proximity + Feature Importance + Soft Memberships)
# ---------------------------------------------------------------------------


def test_random_forest_clustering_and_importance() -> None:
    df = _make_three_cluster_df(n_per_cluster=20, seed=61)
    preds = ["x1", "x2", "x3", "x4"]

    res = run(
        ml_clustering_random_forest,
        df,
        {
            "predictors": preds,
            "numberOfTrees": 80,
            "modelOptimization": "optimized",
            "modelOptimizationMethod": "bic",
            "maxNumberOfClusters": 5,
            "featureImportanceTable": True,
            "featureImportancePermutations": 15,
            "setSeed": True,
            "seed": 17,
            "elbowMethodPlot": True,
            "addPredictions": True,
            "predictionsColumn": "rf_cl",
            "addSoftMemberships": True,
            "softMembershipsColumn": "rf_prox",
        },
    )
    s = res.table("model_summary").rows[0]
    assert s["clusters"] == 3
    assert s["r_squared"] > 0.80

    # Feature importance table sorted descending by Gini importance
    fi_tbl = res.table("feature_importance")
    assert len(fi_tbl.rows) == 4
    ginis = [r["gini"] for r in fi_tbl.rows]
    assert ginis == sorted(ginis, reverse=True)
    assert math.isclose(sum(ginis), 1.0, rel_tol=1e-5)
    assert all(r["perm"] is not None for r in fi_tbl.rows)

    # Soft proximity memberships sum to 1
    S = np.column_stack(
        [res.output_column(f"soft_membership_{k}").to_numpy() for k in range(1, 4)]
    )
    assert S.shape == (60, 3)
    assert np.all(S >= 0.0) and np.all(S <= 1.0 + 1e-9)
    assert np.allclose(np.sum(S, axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. All Shared Plots & Output Columns (t-SNE Parity, Missing Rows Alignment)
# ---------------------------------------------------------------------------


def test_all_shared_plots_and_exports_with_missing_values() -> None:
    df = _make_three_cluster_df(n_per_cluster=18, seed=71, add_missing=True)
    preds = ["x1", "x2", "x3", "x4"]

    # Combined figures + bar plot + ellipse + t-SNE labels & legend + exports
    res1 = run(
        ml_clustering_kmeans,
        df,
        {
            "predictors": preds,
            "modelOptimization": "manual",
            "manualNumberOfClusters": 3,
            "setSeed": True,
            "seed": 33,
            "scaleVariables": False,  # also test unstandardized footnote
            "tsneClusterPlot": True,
            "tsneClusterPlotLabels": True,
            "tsneClusterPlotLegend": True,
            "matrixPlot": True,
            "addEllips": True,
            "clusterMeanPlot": True,
            "clusterMeanPlotBarPlot": True,
            "clusterMeanPlotSingleFigure": True,
            "clusterDensityPlot": True,
            "clusterDensityPlotSingleFigure": True,
            "addPredictions": True,
            "predictionsColumn": "cl_pred",
            "addTsneCoordinates": True,
            "tsneCoordinatesColumn": "tsne_xy",
        },
    )
    assert_valid_document(res1.document)
    assert res1.table("model_summary").rows[0]["n"] == 52  # 54 - 2 rows with missing values
    fn_summary = " ".join(f.text for f in res1.table("model_summary").footnotes)
    assert "unstandardized" in fn_summary.lower()
    assert "2 observation(s)" in fn_summary

    assert "tsne_cluster_plot" in res1.node_ids
    assert "matrix_plot" in res1.node_ids
    assert "plot_cluster_means" in res1.node_ids
    assert "plot_cluster_densities" in res1.node_ids

    # Sparse row_ids alignment: 52 complete rows out of 54 (skipping rows 0 and 5)
    pred_frame = res1.output_column_frame("predictions")
    assert pred_frame.height == 52
    assert "__row_id" in pred_frame.columns
    rids = pred_frame.get_column("__row_id").to_list()
    assert 0 not in rids and 5 not in rids

    # t-SNE exported coordinates must match plot coordinates identically!
    tsne_1 = res1.output_column("tsne_1").to_numpy()
    tsne_2 = res1.output_column("tsne_2").to_numpy()
    assert tsne_1.size == 52 and tsne_2.size == 52
    assert np.all(np.isfinite(tsne_1)) and np.all(np.isfinite(tsne_2))

    tsne_spec = res1.plot("tsne_cluster_plot").spec
    datasets = tsne_spec.get("datasets", {})
    assert datasets, "Expected inline dataset in t-SNE Vega-Lite spec"
    first_ds = next(iter(datasets.values()))
    plot_dim1 = np.array([row["Dim1"] for row in first_ds], dtype=np.float64)
    plot_dim2 = np.array([row["Dim2"] for row in first_ds], dtype=np.float64)
    assert np.allclose(plot_dim1, tsne_1, atol=1e-12)
    assert np.allclose(plot_dim2, tsne_2, atol=1e-12)

    # Separate figures + point-line mean plot + 2-feature matrix plot
    res2 = run(
        ml_clustering_kmeans,
        df,
        {
            "predictors": ["x1", "x2"],
            "modelOptimization": "manual",
            "manualNumberOfClusters": 3,
            "setSeed": True,
            "seed": 33,
            "matrixPlot": True,
            "addEllips": True,
            "clusterMeanPlot": True,
            "clusterMeanPlotBarPlot": False,
            "clusterMeanPlotSingleFigure": False,
            "clusterDensityPlot": True,
            "clusterDensityPlotSingleFigure": False,
        },
    )
    assert_valid_document(res2.document)
    assert "plot_cluster_means_0" in res2.node_ids
    assert "plot_cluster_means_1" in res2.node_ids
    assert "plot_cluster_density_0" in res2.node_ids
    assert "plot_cluster_density_1" in res2.node_ids


# ---------------------------------------------------------------------------
# 9. D11 Encoded Tokens Safety (Spaces & Unicode, All 6 Analyses)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn", ALL_CLUSTERING_ANALYSES)
def test_d11_encoded_tokens_zero_leaks(name: str, fn: Any, tmp_path: Path) -> None:
    df = _make_unicode_df()
    preds = df.columns
    opts: dict[str, Any] = {
        "predictors": preds,
        "modelOptimization": "manual",
        "manualNumberOfClusters": 3,
        "setSeed": True,
        "seed": 42,
        "tableClusterInformation": True,
        "tableClusterInformationWithinSumOfSquares": True,
        "tableClusterInformationSilhouetteScore": True,
        "tableClusterInformationCentroids": True,
        "tableClusterInformationBetweenSumOfSquares": True,
        "tableClusterInformationTotalSumOfSquares": True,
        "validationMeasures": True,
        "tableClusterMeans": True,
        "matrixPlot": True,
        "clusterMeanPlot": True,
        "clusterDensityPlot": True,
        "addPredictions": True,
        "predictionsColumn": "cluster_out",
    }
    if name == "mlClusteringDensityBased":
        opts["epsilonNeighborhoodSize"] = 1.2
        opts["minCorePoints"] = 4
        opts["kDistancePlot"] = True
    elif name == "mlClusteringHierarchical":
        opts["dendrogram"] = True
    elif name == "mlClusteringModelBased":
        opts["tableModelParameters"] = True
        opts["addSoftMemberships"] = True
        opts["softMembershipsColumn"] = "post"
    elif name == "mlClusteringFuzzyCMeans":
        opts["addSoftMemberships"] = True
        opts["softMembershipsColumn"] = "u_mem"
    elif name == "mlClusteringRandomForest":
        opts["numberOfTrees"] = 40
        opts["featureImportanceTable"] = True
        opts["featureImportancePermutations"] = 10
        opts["addSoftMemberships"] = True
        opts["softMembershipsColumn"] = "rf_mem"

    res = run(fn, df, opts, tmp_path=tmp_path / name, encoded=True)
    assert_valid_document(res.document)
    assert_no_leaked_tokens(res.document, check_ids=True)

    # Verify decoded Unicode display name appears properly in Cluster Means headers
    cm_overtitles = [c.overtitle for c in res.table("table_cluster_means").columns if c.overtitle]
    assert "Sepal Length (cm)" in cm_overtitles
    assert "Petal Width — α" in cm_overtitles

    # Strict RFC 8259 JSON cleanliness (no raw NaN/Inf anywhere)
    dumped = res.document.model_dump_json()
    json.dumps(json.loads(dumped), allow_nan=False)


# ---------------------------------------------------------------------------
# 10. Step Caching (`LocalDiskCas`, `cas_threshold_ms=0`)
# ---------------------------------------------------------------------------


def test_step_caching_warm_hit_on_display_and_plot_toggles(tmp_path: Path) -> None:
    df = _make_three_cluster_df(n_per_cluster=20, seed=81)
    cas = LocalDiskCas(tmp_path / "cas")
    base_opts = {
        "predictors": ["x1", "x2", "x3", "x4"],
        "modelOptimization": "optimized",
        "modelOptimizationMethod": "bic",
        "maxNumberOfClusters": 5,
        "setSeed": True,
        "seed": 42,
        "tsneClusterPlot": True,
    }

    # Cold run: computes clustering sweep + t-SNE
    r_cold = run(
        ml_clustering_kmeans,
        df,
        base_opts,
        tmp_path=tmp_path / "run1",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_cold.stats.misses_persisted >= 2
    assert r_cold.stats.hits == 0
    assert len(r_cold.progress_events) > 0

    # Warm run: toggle display/table/plot/export options — both fit AND t-SNE MUST be cache hits!
    warm_opts = {
        **base_opts,
        "tableClusterInformation": True,
        "tableClusterInformationCentroids": True,
        "tableClusterMeans": True,
        "elbowMethodPlot": True,
        "tsneClusterPlotLabels": True,
        "matrixPlot": True,
        "clusterMeanPlot": True,
        "addPredictions": True,
        "predictionsColumn": "cl",
        "addTsneCoordinates": True,
        "tsneCoordinatesColumn": "tsne",
    }
    r_warm = run(
        ml_clustering_kmeans,
        df,
        warm_opts,
        tmp_path=tmp_path / "run2",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_warm.stats.hits >= 2
    assert r_warm.stats.misses_persisted == 0
    assert r_warm.table("model_summary").rows == r_cold.table("model_summary").rows

    # Hierarchical dendrogram toggle hits cached linkage fit
    h_base = {
        "predictors": ["x1", "x2", "x3", "x4"],
        "modelOptimization": "manual",
        "manualNumberOfClusters": 3,
        "linkage": "wardD2",
    }
    rh1 = run(
        ml_clustering_hierarchical,
        df,
        h_base,
        tmp_path=tmp_path / "h1",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert rh1.stats.misses_persisted == 1
    rh2 = run(
        ml_clustering_hierarchical,
        df,
        {**h_base, "dendrogram": True, "tableClusterMeans": True},
        tmp_path=tmp_path / "h2",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert rh2.stats.hits == 1
    assert rh2.stats.misses_persisted == 0
    assert "dendrogram" in rh2.node_ids


def test_cooperative_cancellation_and_vl6_plot_hygiene() -> None:
    df = _make_three_cluster_df(n_per_cluster=15, seed=91)
    ev = threading.Event()
    ev.set()
    with pytest.raises(jasp.CancelledError):
        run(
            ml_clustering_kmeans,
            df,
            {
                "predictors": ["x1", "x2", "x3", "x4"],
                "modelOptimization": "optimized",
                "maxNumberOfClusters": 5,
            },
            cancel_event=ev,
        )

    # Verify all plots emitted by DBSCAN + K-Means are theme-free and never emit jasp_zoom
    res = run(
        ml_clustering_density_based,
        df,
        {
            "predictors": ["x1", "x2", "x3", "x4"],
            "epsilonNeighborhoodSize": 1.2,
            "minCorePoints": 4,
            "kDistancePlot": True,
            "tsneClusterPlot": True,
            "matrixPlot": True,
            "clusterMeanPlot": True,
            "clusterDensityPlot": True,
        },
    )
    raw = res.document.model_dump_json()
    assert "jasp_zoom" not in raw
    for pid in ("k_distance_plot", "tsne_cluster_plot", "matrix_plot", "plot_cluster_means", "plot_cluster_densities"):
        spec = res.plot(pid).spec
        cfg = spec.get("config", {})
        for forbidden in ("background", "axis", "title", "font", "range"):
            assert forbidden not in cfg, f"Plot '{pid}' config should remain theme-free (found {forbidden!r})"


# ---------------------------------------------------------------------------
# 11. QML Options Parity Check (0 Warnings on All 6 Clustering Analyses)
# ---------------------------------------------------------------------------


def test_qml_options_check_zero_warnings_for_clustering() -> None:
    warnings = assert_valid_module(MODULE, check_qml_options=True)
    clustering_names = {name for name, _ in ALL_CLUSTERING_ANALYSES}
    clustering_warnings = [
        w for w in warnings if any(w.startswith(f"{cname}.qml") for cname in clustering_names)
    ]
    assert clustering_warnings == [], f"Unexpected QML option warnings: {clustering_warnings}"
