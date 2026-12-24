"""All 6 Unsupervised Clustering analyses for NEO JASP Machine Learning (`jaspMachineLearningNeo`).

Analyses:
1. `ml_clustering_density_based`  (`mlClusteringDensityBased`)  — sklearn DBSCAN + k-distance plot
2. `ml_clustering_fuzzy_c_means`  (`mlClusteringFuzzyCMeans`)   — vectorized Bezdek Fuzzy C-Means
3. `ml_clustering_hierarchical`   (`mlClusteringHierarchical`)  — SciPy hierarchical linkage + dendrogram
4. `ml_clustering_model_based`    (`mlClusteringModelBased`)    — sklearn GaussianMixture + parameter tables
5. `ml_clustering_kmeans`         (`mlClusteringKMeans`)        — K-Means / K-Medians / K-Medoids (PAM & CLARA)
6. `ml_clustering_random_forest`  (`mlClusteringRandomForest`)  — Unsupervised RF proximity + Ward clustering
"""

from __future__ import annotations

import warnings
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.manifold import TSNE
from sklearn.metrics import calinski_harabasz_score, silhouette_samples
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

import jasp

from ._common import (
    ClusteringBaseOptions,
    PreparedClusteringData,
    effective_seed,
)
from ._plots import (
    plot_cluster_densities,
    plot_cluster_matrix,
    plot_cluster_means,
    plot_cluster_tsne,
    plot_dendrogram,
    plot_line_curve,
)


# ---------------------------------------------------------------------------
# Option Models (aligned with all 6 mlClustering*.qml forms)
# ---------------------------------------------------------------------------


class _ClusteringOptions(ClusteringBaseOptions):
    """Shared clustering options with QML-aligned defaults."""

    # Match ClusterInfo.qml / Tsne.qml / ClusterMeans.qml / ClusterDensity.qml defaults
    table_cluster_information: bool = Field(default=True, alias="tableClusterInformation")
    table_cluster_information_within_ss: bool = Field(
        default=True, alias="tableClusterInformationWithinSumOfSquares"
    )
    table_cluster_information_silhouette: bool = Field(
        default=False, alias="tableClusterInformationSilhouetteScore"
    )
    tsne_cluster_plot_legend: bool = Field(default=True, alias="tsneClusterPlotLegend")
    cluster_mean_plot_bar_plot: bool = Field(default=True, alias="clusterMeanPlotBarPlot")
    cluster_mean_plot_single_figure: bool = Field(default=True, alias="clusterMeanPlotSingleFigure")
    cluster_density_plot_single_figure: bool = Field(
        default=True, alias="clusterDensityPlotSingleFigure"
    )

    def is_manual(self) -> bool:
        if self.model_optimization == "manual":
            return True
        if self.manual and not self.optimized:
            return True
        return False


class DensityBasedClusteringOptions(_ClusteringOptions):
    """Options for `mlClusteringDensityBased`."""

    model_optimization: str = Field(default="manual", alias="modelOptimization")
    manual: bool = Field(default=True, alias="manual")
    epsilon_neighborhood_size: float = Field(default=2.0, alias="epsilonNeighborhoodSize")
    min_core_points: int = Field(default=5, alias="minCorePoints")
    distance: str = Field(default="normalDensities", alias="distance")
    k_distance_plot: bool = Field(default=False, alias="kDistancePlot")


class FuzzyCMeansClusteringOptions(_ClusteringOptions):
    """Options for `mlClusteringFuzzyCMeans`."""

    max_number_iterations: int = Field(default=25, alias="maxNumberIterations")
    fuzziness_parameter: float = Field(default=2.0, alias="fuzzinessParameter")


class HierarchicalClusteringOptions(_ClusteringOptions):
    """Options for `mlClusteringHierarchical`."""

    distance: str = Field(default="euclidean", alias="distance")
    linkage: str = Field(default="average", alias="linkage")
    dendrogram: bool = Field(default=False, alias="dendrogram")


class ModelBasedClusteringOptions(_ClusteringOptions):
    """Options for `mlClusteringModelBased`."""

    model_name: str = Field(default="auto", alias="modelName")
    max_number_iterations: int = Field(default=25, alias="maxNumberIterations")
    table_model_parameters: bool = Field(default=False, alias="tableModelParameters")


class KMeansClusteringOptions(_ClusteringOptions):
    """Options for `mlClusteringKMeans`."""

    centers: str = Field(default="means", alias="centers")
    algorithm: str = Field(default="Hartigan-Wong", alias="algorithm")
    distance: str = Field(default="euclidean", alias="distance")
    max_number_iterations: int = Field(default=25, alias="maxNumberIterations")
    no_of_random_sets: int = Field(default=25, alias="noOfRandomSets")


class RandomForestClusteringOptions(_ClusteringOptions):
    """Options for `mlClusteringRandomForest`."""

    number_of_trees: int = Field(default=1000, alias="numberOfTrees")
    feature_importance_table: bool = Field(default=False, alias="featureImportanceTable")
    feature_importance_permutations: int = Field(default=50, alias="featureImportancePermutations")


# ---------------------------------------------------------------------------
# Numeric & Statistical Helpers (Classic R `commonMachineLearningClustering.R` parity)
# ---------------------------------------------------------------------------


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _ss_matrix(X: np.ndarray) -> float:
    """Total sum of squared Euclidean deviations from column means (Classic R `.ss`)."""
    if X.shape[0] <= 1:
        return 0.0
    centered = X - np.mean(X, axis=0, keepdims=True)
    return float(np.sum(centered * centered))


def _compute_cluster_ss_and_ic(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    *,
    exclude_zero: bool = False,
) -> dict[str, Any]:
    """Compute per-cluster WSS, TWSS, TSS, BSS, R², AIC, and BIC.

    Labels are 1..k for clusters (and optionally 0 for DBSCAN noise points).
    Matches Classic `jaspMachineLearning` formulas:
        WSS_c = sum_{i in C_c} ||x_i - mean(C_c)||^2
        TSS   = sum_{i} ||x_i - mean(X)||^2  (over non-noise observations when exclude_zero=True)
        BSS   = max(0, TSS - sum(WSS_c))
        AIC   = sum(WSS_c) + 2 * p * k
        BIC   = sum(WSS_c) + log(n) * p * k
    """
    n, p = X.shape
    wss_list: list[float] = []
    sizes: list[int] = []

    for c in range(1, k + 1):
        sub = X[labels == c]
        sizes.append(int(sub.shape[0]))
        wss_list.append(_ss_matrix(sub))

    twss = float(sum(wss_list))
    if exclude_zero:
        X_active = X[labels > 0]
        tss = _ss_matrix(X_active) if X_active.shape[0] > 1 else 0.0
    else:
        tss = _ss_matrix(X)

    bss = max(0.0, tss - twss)
    if tss > 1e-15:
        r_squared: float | None = float(np.clip(bss / tss, 0.0, 1.0))
    elif k == 1:
        r_squared = 0.0
    else:
        r_squared = None

    aic = float(twss + 2.0 * p * k) if k > 0 else 0.0
    bic = float(twss + np.log(max(1, n)) * p * k) if k > 0 else 0.0

    return {
        "sizes": sizes,
        "wss": wss_list,
        "twss": twss,
        "tss": tss,
        "bss": bss,
        "r_squared": r_squared,
        "aic": aic,
        "bic": bic,
    }


def _compute_silhouettes(
    X_or_D: np.ndarray,
    labels: np.ndarray,
    cluster_ids: list[int],
    *,
    metric: str = "euclidean",
) -> tuple[float, list[float]]:
    """Safely compute overall and per-cluster silhouette scores."""
    n = int(labels.size)
    uniq = np.unique(labels)
    if uniq.size < 2 or uniq.size >= n:
        return 0.0, [0.0 for _ in cluster_ids]

    try:
        if metric == "precomputed":
            D = np.array(X_or_D, dtype=np.float64, copy=True)
            D = np.nan_to_num(D, nan=1.0, posinf=1.0, neginf=0.0)
            D = np.clip(D, 0.0, None)
            np.fill_diagonal(D, 0.0)
            samples = silhouette_samples(D, labels, metric="precomputed")
        else:
            samples = silhouette_samples(X_or_D, labels, metric=metric)
    except Exception:
        return 0.0, [0.0 for _ in cluster_ids]

    samples = np.nan_to_num(samples, nan=0.0)
    avg = float(np.mean(samples))
    per_cluster: list[float] = []
    for cid in cluster_ids:
        mask = labels == cid
        if np.any(mask):
            per_cluster.append(float(np.mean(samples[mask])))
        else:
            per_cluster.append(0.0)
    return avg, per_cluster


def _correlation_distance_matrix(X: np.ndarray) -> np.ndarray:
    """Compute pairwise Pearson correlation distance `1 - r(x_i, x_j)` between rows safely."""
    n = X.shape[0]
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    # Center each row across features
    centered = X - np.mean(X, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    zero_var = (norms.ravel() <= 1e-12) | ~np.isfinite(norms.ravel())
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = centered / safe_norms
    corr = unit @ unit.T
    corr = np.clip(corr, -1.0, 1.0)
    D = 1.0 - corr
    if np.any(zero_var):
        D[zero_var, :] = 1.0
        D[:, zero_var] = 1.0
    D = np.nan_to_num(D, nan=1.0)
    D = np.clip(D, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    return D


def _select_optimal_k(
    ks: list[int],
    aic_store: list[float | None],
    bic_store: list[float | None],
    silh_store: list[float | None],
    method: str,
) -> int:
    """Choose best K from sweep arrays according to `aic`, `bic`, or `silhouette`."""
    m = (method or "bic").lower()
    if m == "silhouette":
        valid = [(k, v) for k, v in zip(ks, silh_store) if v is not None and np.isfinite(v)]
        return max(valid, key=lambda t: t[1])[0] if valid else ks[0]
    if m == "aic":
        valid = [(k, v) for k, v in zip(ks, aic_store) if v is not None and np.isfinite(v)]
        return min(valid, key=lambda t: t[1])[0] if valid else ks[0]
    # Default: BIC
    valid = [(k, v) for k, v in zip(ks, bic_store) if v is not None and np.isfinite(v)]
    return min(valid, key=lambda t: t[1])[0] if valid else ks[0]


def _remap_sequential_labels(raw_labels: np.ndarray) -> np.ndarray:
    """Remap positive cluster labels cleanly to consecutive integers `1..K`."""
    uniq = sorted(int(u) for u in np.unique(raw_labels))
    mapping = {u: idx + 1 for idx, u in enumerate(uniq)}
    return np.array([mapping[int(v)] for v in raw_labels], dtype=np.int64)


def _kmeans_pp_init(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
    *,
    metric: str = "euclidean",
) -> np.ndarray:
    """Deterministic k-means++ seeding returning `k` initial center rows `(k, p)`."""
    n = X.shape[0]
    chosen: list[int] = [int(rng.integers(0, n))]
    for _ in range(1, k):
        centers = X[chosen]
        if metric == "manhattan":
            dists = cdist(X, centers, metric="cityblock")
            min_d = np.min(dists, axis=1)
            weights = min_d
        else:
            dists = cdist(X, centers, metric="sqeuclidean")
            min_d = np.min(dists, axis=1)
            weights = min_d
        weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
        weights[chosen] = 0.0
        total = float(np.sum(weights))
        if total > 0.0:
            probs = weights / total
            nxt = int(rng.choice(n, p=probs))
        else:
            remaining = [i for i in range(n) if i not in chosen]
            nxt = int(rng.choice(remaining)) if remaining else int(rng.integers(0, n))
        chosen.append(nxt)
    return X[chosen].copy()


# ---------------------------------------------------------------------------
# Cached Shared Computations (`@jasp.step(cache="auto")`)
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _step_compute_validation_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute Classic `fpc::cluster.stats` evaluation metrics based on Euclidean distance."""
    # Evaluate on non-noise observations (labels > 0)
    active_mask = labels > 0
    X_act = X[active_mask]
    lbl_act = labels[active_mask]
    uniq = np.unique(lbl_act)

    if uniq.size < 2 or X_act.shape[0] <= uniq.size:
        return {
            "computable": False,
            "n_clusters": int(uniq.size),
            "subsampled": False,
            "max_diameter": None,
            "min_separation": None,
            "pearson_gamma": None,
            "dunn": None,
            "entropy": None,
            "calinski_harabasz": None,
        }

    n_act = X_act.shape[0]
    # Entropy on all active observations
    _, counts = np.unique(lbl_act, return_counts=True)
    probs = counts.astype(np.float64) / float(n_act)
    entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-15))))

    # Calinski-Harabasz index on all active observations
    try:
        ch_val = _safe_float(calinski_harabasz_score(X_act, lbl_act))
    except Exception:
        ch_val = None

    # Pairwise Euclidean distance metrics (stratified cap at 1500 rows for O(n^2) safety)
    subsampled = False
    if n_act > 1500:
        subsampled = True
        rng = np.random.default_rng(42)
        keep_idx: list[int] = []
        for u in uniq:
            u_idx = np.flatnonzero(lbl_act == u)
            take = max(1, int(round(1500 * (u_idx.size / n_act))))
            take = min(take, u_idx.size)
            keep_idx.extend(rng.choice(u_idx, size=take, replace=False).tolist())
        keep_arr = np.sort(np.asarray(keep_idx[:1500], dtype=np.int64))
        X_pair = X_act[keep_arr]
        lbl_pair = lbl_act[keep_arr]
    else:
        X_pair = X_act
        lbl_pair = lbl_act

    d_vec = pdist(X_pair, metric="euclidean")
    m = X_pair.shape[0]
    iu, ju = np.triu_indices(m, k=1)
    same_mask = lbl_pair[iu] == lbl_pair[ju]
    diff_mask = ~same_mask

    max_diam = float(np.max(d_vec[same_mask])) if np.any(same_mask) else 0.0
    min_sep = float(np.min(d_vec[diff_mask])) if np.any(diff_mask) else 0.0
    dunn = float(min_sep / max_diam) if max_diam > 1e-15 else None

    # Pearson's gamma: correlation between pairwise distance and between-cluster indicator (0=same, 1=different)
    diff_ind = diff_mask.astype(np.float64)
    if np.std(d_vec) > 1e-15 and np.std(diff_ind) > 1e-15:
        pg = _safe_float(np.corrcoef(d_vec, diff_ind)[0, 1])
    else:
        pg = None

    return {
        "computable": True,
        "n_clusters": int(uniq.size),
        "subsampled": subsampled,
        "max_diameter": _safe_float(max_diam),
        "min_separation": _safe_float(min_sep),
        "pearson_gamma": pg,
        "dunn": _safe_float(dunn),
        "entropy": _safe_float(entropy),
        "calinski_harabasz": ch_val,
    }


@jasp.step(cache="auto")
def _step_compute_tsne(X: np.ndarray, seed: int) -> dict[str, Any]:
    """Compute cached 2D t-SNE embedding (shared by t-SNE plot & exported coordinates)."""
    # Deduplicate rows cleanly (matching Classic R's Rtsne duplicate handling)
    X_rounded = np.round(X, decimals=12)
    _, unique_idx, inverse_idx = np.unique(
        X_rounded, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(unique_idx)
    inv_map = np.empty_like(order)
    inv_map[order] = np.arange(order.size)
    unique_ordered = unique_idx[order]
    inverse_ordered = inv_map[inverse_idx]

    n_unique = int(unique_ordered.size)
    if n_unique < 5:
        return {
            "coords": None,
            "error": "t-SNE requires at least 5 unique rows in the predictor data.",
        }

    X_uniq = X[unique_ordered]
    perp = float(min(30, max(2, (n_unique - 1) // 3)))
    perp = min(perp, float(n_unique - 1) - 1e-3)
    method = "barnes_hut" if n_unique >= 15 else "exact"
    init = "pca" if X_uniq.shape[1] >= 2 else "random"

    jasp.check_cancelled()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tsne = TSNE(
            n_components=2,
            perplexity=perp,
            init=init,
            learning_rate="auto",
            method=method,
            random_state=int(seed),
            max_iter=500,
        )
        uniq_coords = np.asarray(tsne.fit_transform(X_uniq), dtype=np.float64)

    full_coords = uniq_coords[inverse_ordered]
    return {"coords": full_coords, "error": None}


# ---------------------------------------------------------------------------
# Engine 1: Density-Based Clustering (DBSCAN)
# ---------------------------------------------------------------------------


def _normalize_dbscan_distance(distance: str) -> str:
    d = (distance or "normalDensities").strip().lower()
    if d in ("correlateddensities", "correlated", "correlation", "pearson", "pearsoncorrelation"):
        return "correlation"
    if d in ("manhattan", "cityblock", "l1"):
        return "manhattan"
    if d == "cosine":
        return "cosine"
    return "euclidean"


@jasp.step(cache="auto")
def _step_fit_dbscan(
    X: np.ndarray,
    eps: float,
    min_samples: int,
    distance_mode: str,
) -> dict[str, Any]:
    """Fit DBSCAN and compute cluster statistics."""
    jasp.check_cancelled()
    n = X.shape[0]
    eps_val = max(1e-6, float(eps))
    min_pts = max(1, int(min_samples))

    if distance_mode == "correlation":
        D = _correlation_distance_matrix(X)
        raw = DBSCAN(eps=eps_val, min_samples=min_pts, metric="precomputed").fit_predict(D)
        silh_input = D
        silh_metric = "precomputed"
    else:
        raw = DBSCAN(eps=eps_val, min_samples=min_pts, metric=distance_mode).fit_predict(X)
        silh_input = X
        silh_metric = distance_mode

    # Convert sklearn labels (-1 = noise, 0..K-1 = clusters) to Classic JASP (0 = noise, 1..K = clusters)
    labels = np.where(raw < 0, 0, raw + 1).astype(np.int64)
    n_noise = int(np.sum(labels == 0))
    pos_labels = sorted(int(u) for u in np.unique(labels) if u > 0)
    k = len(pos_labels)
    if k > 0:
        remap = {old: idx + 1 for idx, old in enumerate(pos_labels)}
        labels = np.array([0 if v == 0 else remap[int(v)] for v in labels], dtype=np.int64)

    zero_mark = k == 0
    one_mark = (k == 1) and (n_noise == 0)

    ss = _compute_cluster_ss_and_ic(X, labels, k, exclude_zero=True)

    if zero_mark or one_mark:
        avg_silh = 0.0
        cluster_silhs = [0.0 for _ in range(k)]
    else:
        cid_list = ([0] if n_noise > 0 else []) + list(range(1, k + 1))
        avg_silh, all_silhs = _compute_silhouettes(
            silh_input, labels, cid_list, metric=silh_metric
        )
        cluster_silhs = all_silhs[1:] if n_noise > 0 else all_silhs

    return {
        "labels": labels,
        "n_clusters": k,
        "n_noise": n_noise,
        "sizes": ss["sizes"],
        "wss": ss["wss"],
        "twss": ss["twss"],
        "tss": ss["tss"],
        "bss": ss["bss"],
        "r_squared": ss["r_squared"],
        "aic": ss["aic"],
        "bic": ss["bic"],
        "avg_silhouette": avg_silh,
        "cluster_silhouettes": cluster_silhs,
        "zero_mark": zero_mark,
        "one_mark": one_mark,
        "centroids": None,
        "soft_memberships": None,
        "sweep": None,
        "n_total": n,
    }


@jasp.step(cache="auto")
def _step_dbscan_kdist(X: np.ndarray, min_samples: int, distance_mode: str) -> dict[str, Any]:
    """Compute sorted k-nearest-neighbor distances and curvature knee estimate."""
    jasp.check_cancelled()
    X_uniq = np.unique(np.round(X, decimals=12), axis=0)
    m = X_uniq.shape[0]
    if m < 2:
        return {"sorted_dists": np.zeros(m, dtype=np.float64), "k_used": 1, "knee_y": None}

    k_used = max(1, min(int(min_samples), m - 1))
    if distance_mode == "correlation":
        D = _correlation_distance_matrix(X_uniq)
        nn = NearestNeighbors(n_neighbors=k_used + 1, metric="precomputed").fit(D)
        dists, _ = nn.kneighbors(D)
    else:
        nn = NearestNeighbors(n_neighbors=k_used + 1, metric=distance_mode).fit(X_uniq)
        dists, _ = nn.kneighbors(X_uniq)

    kth = np.sort(dists[:, k_used].astype(np.float64))

    # Non-recursive Kneedle knee detector (max perpendicular distance to chord)
    knee_y: float | None = None
    if kth.size >= 5:
        xs = np.linspace(0.0, 1.0, kth.size)
        y_span = float(kth[-1] - kth[0])
        if y_span > 1e-12:
            ys = (kth - kth[0]) / y_span
            # For an increasing convex k-distance curve, knee maximizes (x - y)
            diff = xs - ys
            knee_idx = int(np.argmax(diff))
            knee_y = _safe_float(kth[knee_idx])

    return {"sorted_dists": kth, "k_used": k_used, "knee_y": knee_y}


def _plot_k_distance(
    sorted_dists: np.ndarray,
    *,
    k_used: int,
    eps: float,
    knee_y: float | None,
) -> alt.LayerChart | alt.Chart:
    """Theme-free Vega-Lite v6 k-distance curve with epsilon and suggested knee lines."""
    m = int(sorted_dists.size)
    df = pl.DataFrame(
        {
            "Point": list(range(1, m + 1)),
            "Distance": sorted_dists.tolist(),
        }
    )
    y_title = f"{k_used}-Nearest Neighbors Distance"
    curve = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("Point:Q", title="Points Sorted by Distance"),
            y=alt.Y("Distance:Q", title=y_title),
            tooltip=[
                alt.Tooltip("Point:Q", title="Sorted Point", format="d"),
                alt.Tooltip("Distance:Q", title="k-NN Distance", format=".4f"),
            ],
        )
    )

    ref_rows: list[dict[str, Any]] = [
        {"Value": float(eps), "Reference": f"Selected epsilon ({eps:.2f})"}
    ]
    if knee_y is not None and np.isfinite(knee_y):
        ref_rows.append(
            {"Value": float(knee_y), "Reference": f"Maximum curvature ({knee_y:.2f})"}
        )

    ref_df = pl.DataFrame(ref_rows)
    rules = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            y=alt.Y("Value:Q", title=y_title),
            color=alt.Color("Reference:N", legend=alt.Legend(title="Reference")),
            tooltip=[
                alt.Tooltip("Reference:N"),
                alt.Tooltip("Value:Q", format=".4f"),
            ],
        )
    )
    return alt.layer(curve, rules).properties(width=440, height=300)


# ---------------------------------------------------------------------------
# Engine 2: Vectorized Bezdek Fuzzy C-Means
# ---------------------------------------------------------------------------


def _fit_single_fcm(
    X: np.ndarray,
    k: int,
    m: float,
    max_iter: int,
    seed: int,
    *,
    n_init: int = 5,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized Bezdek Fuzzy C-Means returning `(labels_1based, centers, U)`."""
    n, p = X.shape
    rng = np.random.default_rng(seed)
    crisp = m <= 1.0 + 1e-6

    best_obj = np.inf
    best_centers: np.ndarray | None = None
    best_U: np.ndarray | None = None

    for _restart in range(max(1, n_init)):
        centers = _kmeans_pp_init(X, k, rng, metric="euclidean")
        U = np.full((n, k), 1.0 / k, dtype=np.float64)

        for _it in range(max(1, max_iter)):
            sq_dists = cdist(X, centers, metric="sqeuclidean")

            if crisp:
                nearest = np.argmin(sq_dists, axis=1)
                U_new = np.zeros((n, k), dtype=np.float64)
                U_new[np.arange(n), nearest] = 1.0
            else:
                exp = 1.0 / (m - 1.0)
                zero_mask = sq_dists <= 1e-12
                has_zero = np.any(zero_mask, axis=1)
                U_new = np.zeros((n, k), dtype=np.float64)

                if np.any(has_zero):
                    zm = zero_mask[has_zero].astype(np.float64)
                    U_new[has_zero] = zm / np.sum(zm, axis=1, keepdims=True)

                non_zero = ~has_zero
                if np.any(non_zero):
                    d_nz = sq_dists[non_zero]
                    d_min = np.min(d_nz, axis=1, keepdims=True)
                    # Numerically stable ratio in [1, inf) -> scaled weights in (0, 1]
                    ratio = d_nz / np.maximum(d_min, 1e-15)
                    log_w = -exp * np.log(ratio)
                    # Clamp to avoid underflow to all zeros
                    log_w = np.clip(log_w, -700.0, 0.0)
                    w = np.exp(log_w)
                    w_sum = np.sum(w, axis=1, keepdims=True)
                    U_new[non_zero] = w / np.maximum(w_sum, 1e-15)

            Um = U_new if crisp else np.power(U_new, m)
            denom = np.sum(Um, axis=0)  # (k,)
            new_centers = np.empty((k, p), dtype=np.float64)
            for c in range(k):
                if denom[c] > 1e-12:
                    new_centers[c] = (Um[:, c] @ X) / denom[c]
                else:
                    # Re-seed empty center to farthest point from existing centers
                    far_idx = int(np.argmax(np.min(sq_dists, axis=1)))
                    new_centers[c] = X[far_idx]

            delta = float(np.max(np.abs(U_new - U)))
            U = U_new
            centers = new_centers
            if delta < tol:
                break

        sq_dists_final = cdist(X, centers, metric="sqeuclidean")
        Um_final = U if crisp else np.power(U, m)
        obj = float(np.sum(Um_final * sq_dists_final))
        if obj < best_obj:
            best_obj = obj
            best_centers = centers.copy()
            best_U = U.copy()

    assert best_centers is not None and best_U is not None
    # Normalize rows of U strictly to sum to 1
    row_sums = np.sum(best_U, axis=1, keepdims=True)
    best_U = best_U / np.where(row_sums > 1e-15, row_sums, 1.0)
    labels = (np.argmax(best_U, axis=1) + 1).astype(np.int64)

    # Guarantee every cluster 1..k has >= 1 hard observation (prevents empty clusters for huge m)
    counts = np.bincount(labels, minlength=k + 1)
    for c in range(1, k + 1):
        if counts[c] == 0:
            order = np.argsort(-best_U[:, c - 1])
            for idx in order:
                old_c = int(labels[idx])
                if counts[old_c] > 1:
                    counts[old_c] -= 1
                    counts[c] += 1
                    labels[idx] = c
                    break

    return labels, best_centers, best_U


@jasp.step(cache="auto")
def _step_fit_fuzzy_cmeans(
    X: np.ndarray,
    is_manual: bool,
    manual_k: int,
    max_k: int,
    opt_method: str,
    max_iter: int,
    fuzziness: float,
    seed: int,
) -> dict[str, Any]:
    """Fit Fuzzy C-Means with optional K-sweep optimization."""
    n = X.shape[0]
    n_uniq = int(np.unique(np.round(X, decimals=12), axis=0).shape[0])
    upper_k = max(2, min(n - 1, n_uniq))
    m_val = max(1.0, float(fuzziness))
    iters = max(1, int(max_iter))

    sweep: dict[str, Any] | None = None
    if is_manual:
        best_k = max(2, min(int(manual_k), upper_k))
        jasp.check_cancelled()
        labels, centroids, U = _fit_single_fcm(X, best_k, m_val, iters, seed, n_init=5)
    else:
        k_hi = max(2, min(int(max_k), upper_k))
        ks = list(range(2, k_hi + 1))
        wss_store: list[float | None] = []
        aic_store: list[float | None] = []
        bic_store: list[float | None] = []
        silh_store: list[float | None] = []
        fitted_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        with jasp.progress("Optimizing Fuzzy C-Means", total=len(ks)) as bar:
            for k in ks:
                jasp.check_cancelled()
                lbl_k, cen_k, u_k = _fit_single_fcm(X, k, m_val, iters, seed + k, n_init=3)
                fitted_by_k[k] = (lbl_k, cen_k, u_k)
                ss_k = _compute_cluster_ss_and_ic(X, lbl_k, k)
                avg_s, _ = _compute_silhouettes(X, lbl_k, list(range(1, k + 1)))
                wss_store.append(ss_k["twss"])
                aic_store.append(ss_k["aic"])
                bic_store.append(ss_k["bic"])
                silh_store.append(avg_s)
                bar.advance(1, message=f"Optimizing Fuzzy C-Means (K = {k})")

        best_k = _select_optimal_k(ks, aic_store, bic_store, silh_store, opt_method)
        labels, centroids, U = fitted_by_k[best_k]
        sweep = {
            "ks": ks,
            "wss": wss_store,
            "aic": aic_store,
            "bic": bic_store,
            "silhouette": silh_store,
            "max_k_eff": k_hi,
        }

    ss = _compute_cluster_ss_and_ic(X, labels, best_k)
    avg_silh, cl_silhs = _compute_silhouettes(X, labels, list(range(1, best_k + 1)))

    return {
        "labels": labels,
        "n_clusters": best_k,
        "n_noise": 0,
        "sizes": ss["sizes"],
        "wss": ss["wss"],
        "twss": ss["twss"],
        "tss": ss["tss"],
        "bss": ss["bss"],
        "r_squared": ss["r_squared"],
        "aic": ss["aic"],
        "bic": ss["bic"],
        "avg_silhouette": avg_silh,
        "cluster_silhouettes": cl_silhs,
        "centroids": centroids,
        "soft_memberships": U,
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Engine 3: Hierarchical Clustering
# ---------------------------------------------------------------------------


def _map_hierarchical_linkage(name: str) -> str:
    low = (name or "average").strip().lower()
    mapping = {
        "average": "average",
        "single": "single",
        "complete": "complete",
        "centroid": "centroid",
        "median": "median",
        "wardd": "ward",
        "ward.d": "ward",
        "wardd2": "ward",
        "ward.d2": "ward",
        "ward": "ward",
        "mcquitty": "weighted",
        "weighted": "weighted",
    }
    return mapping.get(low, "average")


def _normalize_hierarchical_distance(distance: str) -> str:
    d = (distance or "euclidean").strip().lower()
    if d in ("pearsoncorrelation", "correlation", "pearson"):
        return "correlation"
    if d in ("manhattan", "cityblock", "l1"):
        return "manhattan"
    return "euclidean"


@jasp.step(cache="auto")
def _step_fit_hierarchical(
    X: np.ndarray,
    is_manual: bool,
    manual_k: int,
    max_k: int,
    opt_method: str,
    distance_mode: str,
    linkage_mode: str,
) -> dict[str, Any]:
    """Compute SciPy hierarchical linkage once and evaluate fixed or optimized K."""
    jasp.check_cancelled()
    n = X.shape[0]
    upper_k = max(2, n - 1)
    scipy_link = _map_hierarchical_linkage(linkage_mode)

    if distance_mode == "correlation":
        D_sq = _correlation_distance_matrix(X)
        d_cond = squareform(D_sq, checks=False)
        silh_input = D_sq
        silh_metric = "precomputed"
    elif distance_mode == "manhattan":
        d_cond = pdist(X, metric="cityblock")
        silh_input = X
        silh_metric = "manhattan"
    else:
        d_cond = pdist(X, metric="euclidean")
        silh_input = X
        silh_metric = "euclidean"

    d_cond = np.nan_to_num(d_cond, nan=1.0, posinf=1.0, neginf=0.0)
    d_cond = np.clip(d_cond, 0.0, None)
    Z = linkage(d_cond, method=scipy_link)

    def _cut(k: int) -> tuple[np.ndarray, int]:
        raw = fcluster(Z, t=k, criterion="maxclust")
        lbl = _remap_sequential_labels(raw)
        return lbl, int(np.max(lbl))

    sweep: dict[str, Any] | None = None
    if is_manual:
        req_k = max(2, min(int(manual_k), upper_k))
        labels, best_k = _cut(req_k)
    else:
        k_hi = max(2, min(int(max_k), upper_k))
        ks = list(range(2, k_hi + 1))
        wss_store: list[float | None] = []
        aic_store: list[float | None] = []
        bic_store: list[float | None] = []
        silh_store: list[float | None] = []
        cuts: dict[int, tuple[np.ndarray, int]] = {}

        with jasp.progress("Optimizing Hierarchical Clustering", total=len(ks)) as bar:
            for k in ks:
                jasp.check_cancelled()
                lbl_k, k_act = _cut(k)
                cuts[k] = (lbl_k, k_act)
                ss_k = _compute_cluster_ss_and_ic(X, lbl_k, k_act)
                avg_s, _ = _compute_silhouettes(
                    silh_input, lbl_k, list(range(1, k_act + 1)), metric=silh_metric
                )
                wss_store.append(ss_k["twss"])
                aic_store.append(ss_k["aic"])
                bic_store.append(ss_k["bic"])
                silh_store.append(avg_s)
                bar.advance(1, message=f"Optimizing Hierarchical Clustering (K = {k})")

        chosen_k = _select_optimal_k(ks, aic_store, bic_store, silh_store, opt_method)
        labels, best_k = cuts[chosen_k]
        sweep = {
            "ks": ks,
            "wss": wss_store,
            "aic": aic_store,
            "bic": bic_store,
            "silhouette": silh_store,
            "max_k_eff": k_hi,
        }

    ss = _compute_cluster_ss_and_ic(X, labels, best_k)
    avg_silh, cl_silhs = _compute_silhouettes(
        silh_input, labels, list(range(1, best_k + 1)), metric=silh_metric
    )

    return {
        "labels": labels,
        "n_clusters": best_k,
        "n_noise": 0,
        "sizes": ss["sizes"],
        "wss": ss["wss"],
        "twss": ss["twss"],
        "tss": ss["tss"],
        "bss": ss["bss"],
        "r_squared": ss["r_squared"],
        "aic": ss["aic"],
        "bic": ss["bic"],
        "avg_silhouette": avg_silh,
        "cluster_silhouettes": cl_silhs,
        "centroids": None,
        "soft_memberships": None,
        "linkage_matrix": Z,
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Engine 4: Model-Based Clustering (Gaussian Mixture Models)
# ---------------------------------------------------------------------------

_MCLUST_TO_SKLEARN_COV: dict[str, str] = {
    "EII": "spherical",
    "VII": "spherical",
    "EEI": "diag",
    "VEI": "diag",
    "EVI": "diag",
    "VVI": "diag",
    "EEE": "tied",
    "VEE": "full",
    "EVE": "full",
    "VVE": "full",
    "EEV": "full",
    "VEV": "full",
    "EVV": "full",
    "VVV": "full",
}

_SKLEARN_COV_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "spherical": ("VII", "spherical with unequal volume"),
    "diag": ("VVI", "diagonal with varying volume and shape"),
    "tied": ("EEE", "ellipsoidal with equal volume, shape, and orientation"),
    "full": ("VVV", "ellipsoidal with varying volume, shape, and orientation"),
}


def _extract_gmm_variances_and_covs(
    gmm: GaussianMixture,
    p: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return `(variances_k_by_p, list_of_k_pxp_cov_matrices)` for any sklearn `covariance_type`."""
    k = int(gmm.n_components)
    cov_type = str(gmm.covariance_type)
    covs = np.asarray(gmm.covariances_, dtype=np.float64)

    variances = np.zeros((k, p), dtype=np.float64)
    cov_mats: list[np.ndarray] = []

    if cov_type == "spherical":
        for c in range(k):
            v = float(covs[c])
            variances[c, :] = v
            cov_mats.append(np.eye(p, dtype=np.float64) * v)
    elif cov_type == "diag":
        variances[:, :] = covs
        for c in range(k):
            cov_mats.append(np.diag(covs[c]))
    elif cov_type == "tied":
        diag_v = np.diag(covs)
        for c in range(k):
            variances[c, :] = diag_v
            cov_mats.append(covs.copy())
    else:  # full
        for c in range(k):
            variances[c, :] = np.diag(covs[c])
            cov_mats.append(covs[c].copy())

    return variances, cov_mats


def _fit_best_gmm_for_k(
    X: np.ndarray,
    k: int,
    model_name: str,
    max_iter: int,
    seed: int,
) -> tuple[GaussianMixture | None, str]:
    """Fit sklearn `GaussianMixture` for given `k`, selecting best covariance structure if `auto`."""
    if (model_name or "auto").lower() == "auto":
        candidates = ("spherical", "diag", "tied", "full")
    else:
        candidates = (_MCLUST_TO_SKLEARN_COV.get(model_name, "full"),)

    best_gmm: GaussianMixture | None = None
    best_cov = candidates[0]
    best_gmm_bic = np.inf

    for cov_type in candidates:
        for reg in (1e-6, 1e-4, 1e-2):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    gmm = GaussianMixture(
                        n_components=k,
                        covariance_type=cov_type,
                        max_iter=max(1, int(max_iter)),
                        n_init=3,
                        reg_covar=reg,
                        random_state=int(seed),
                    ).fit(X)
                gmm_bic = float(gmm.bic(X))
                if np.isfinite(gmm_bic) and gmm_bic < best_gmm_bic:
                    best_gmm_bic = gmm_bic
                    best_gmm = gmm
                    best_cov = cov_type
                break
            except Exception:
                continue

    return best_gmm, best_cov


@jasp.step(cache="auto")
def _step_fit_model_based(
    X: np.ndarray,
    is_manual: bool,
    manual_k: int,
    max_k: int,
    opt_method: str,
    model_name: str,
    max_iter: int,
    seed: int,
) -> dict[str, Any]:
    """Fit Gaussian Mixture Model with fixed or optimized K and covariance structure."""
    n, p = X.shape
    upper_k = max(2, n - 1)
    iters = max(1, int(max_iter))

    sweep: dict[str, Any] | None = None
    if is_manual:
        best_k = max(2, min(int(manual_k), upper_k))
        jasp.check_cancelled()
        best_gmm, best_cov = _fit_best_gmm_for_k(X, best_k, model_name, iters, seed)
        if best_gmm is None:
            raise ValueError(
                f"The {best_k}-component {model_name} Gaussian mixture model could not be fitted."
            )
    else:
        k_hi = max(2, min(int(max_k), upper_k))
        ks = list(range(2, k_hi + 1))
        wss_store: list[float | None] = []
        aic_store: list[float | None] = []
        bic_store: list[float | None] = []
        silh_store: list[float | None] = []
        fitted_by_k: dict[int, tuple[GaussianMixture, str]] = {}

        with jasp.progress("Optimizing Model-Based Clustering", total=len(ks)) as bar:
            for k in ks:
                jasp.check_cancelled()
                gmm_k, cov_k = _fit_best_gmm_for_k(X, k, model_name, iters, seed + k)
                if gmm_k is None:
                    wss_store.append(None)
                    aic_store.append(None)
                    bic_store.append(None)
                    silh_store.append(None)
                    bar.advance(1, message=f"Optimizing Model-Based Clustering (K = {k})")
                    continue
                fitted_by_k[k] = (gmm_k, cov_k)
                lbl_k = (gmm_k.predict(X) + 1).astype(np.int64)
                ss_k = _compute_cluster_ss_and_ic(X, lbl_k, k)
                avg_s, _ = _compute_silhouettes(X, lbl_k, list(range(1, k + 1)))
                wss_store.append(ss_k["twss"])
                aic_store.append(ss_k["aic"])
                bic_store.append(ss_k["bic"])
                silh_store.append(avg_s)
                bar.advance(1, message=f"Optimizing Model-Based Clustering (K = {k})")

        if not fitted_by_k:
            raise ValueError("No Gaussian mixture model could be fitted for the specified range.")

        valid_ks = [k for k in ks if k in fitted_by_k]
        valid_aic = [aic_store[ks.index(k)] for k in valid_ks]
        valid_bic = [bic_store[ks.index(k)] for k in valid_ks]
        valid_silh = [silh_store[ks.index(k)] for k in valid_ks]
        best_k = _select_optimal_k(valid_ks, valid_aic, valid_bic, valid_silh, opt_method)
        best_gmm, best_cov = fitted_by_k[best_k]
        sweep = {
            "ks": ks,
            "wss": wss_store,
            "aic": aic_store,
            "bic": bic_store,
            "silhouette": silh_store,
            "max_k_eff": k_hi,
        }

    labels = (best_gmm.predict(X) + 1).astype(np.int64)
    proba = np.asarray(best_gmm.predict_proba(X), dtype=np.float64)
    row_sums = np.sum(proba, axis=1, keepdims=True)
    proba = proba / np.where(row_sums > 1e-15, row_sums, 1.0)

    ss = _compute_cluster_ss_and_ic(X, labels, best_k)
    avg_silh, cl_silhs = _compute_silhouettes(X, labels, list(range(1, best_k + 1)))
    variances, cov_mats = _extract_gmm_variances_and_covs(best_gmm, p)

    return {
        "labels": labels,
        "n_clusters": best_k,
        "n_noise": 0,
        "sizes": ss["sizes"],
        "wss": ss["wss"],
        "twss": ss["twss"],
        "tss": ss["tss"],
        "bss": ss["bss"],
        "r_squared": ss["r_squared"],
        "aic": ss["aic"],
        "bic": ss["bic"],
        "avg_silhouette": avg_silh,
        "cluster_silhouettes": cl_silhs,
        "centroids": np.asarray(best_gmm.means_, dtype=np.float64),
        "soft_memberships": proba,
        "covariance_type": best_cov,
        "requested_model": model_name,
        "gmm_weights": np.asarray(best_gmm.weights_, dtype=np.float64),
        "gmm_means": np.asarray(best_gmm.means_, dtype=np.float64),
        "gmm_variances": variances,
        "gmm_covariances": cov_mats,
        "gmm_loglik": _safe_float(best_gmm.score(X) * n),
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Engine 5: Neighborhood-Based (K-Means, K-Medians, K-Medoids PAM / CLARA)
# ---------------------------------------------------------------------------


def _fit_single_kmedians(
    X: np.ndarray,
    k: int,
    max_iter: int,
    n_init: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean vectorized L1 (Manhattan) K-Medians returning `(labels_1based, centers)`."""
    n, p = X.shape
    rng = np.random.default_rng(seed)
    n_starts = max(1, min(int(n_init), 50))
    iters = max(1, int(max_iter))

    best_cost = np.inf
    best_labels: np.ndarray | None = None
    best_centers: np.ndarray | None = None

    for _ in range(n_starts):
        centers = _kmeans_pp_init(X, k, rng, metric="manhattan")
        labels = np.zeros(n, dtype=np.int64)

        for _it in range(iters):
            dists = cdist(X, centers, metric="cityblock")
            new_labels = np.argmin(dists, axis=1).astype(np.int64)

            # Repair empty clusters using farthest observation
            for c in range(k):
                if not np.any(new_labels == c):
                    min_d = np.min(dists, axis=1)
                    counts = np.bincount(new_labels, minlength=k)
                    candidates = np.flatnonzero(counts[new_labels] > 1)
                    if candidates.size > 0:
                        far = candidates[int(np.argmax(min_d[candidates]))]
                        new_labels[far] = c

            new_centers = np.empty((k, p), dtype=np.float64)
            for c in range(k):
                members = X[new_labels == c]
                new_centers[c] = np.median(members, axis=0) if members.shape[0] > 0 else centers[c]

            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers, atol=1e-7):
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers

        final_dists = cdist(X, centers, metric="cityblock")
        cost = float(np.sum(final_dists[np.arange(n), labels]))
        if cost < best_cost:
            best_cost = cost
            best_labels = labels.copy()
            best_centers = centers.copy()

    assert best_labels is not None and best_centers is not None
    return best_labels + 1, best_centers


def _pam_from_distance_matrix(
    D: np.ndarray,
    k: int,
    rng: np.random.Generator,
    *,
    n_random_starts: int = 1,
    max_swaps: int = 50,
) -> tuple[np.ndarray, np.ndarray, float]:
    """PAM (BUILD + Voronoi-medoid + greedy swap refinement) on precomputed `(n, n)` matrix `D`."""
    n = D.shape[0]

    def _refine(medoids_init: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        meds = medoids_init.astype(np.int64).copy()
        # Phase 1: fast alternating Voronoi-medoid refinement
        for _ in range(25):
            sub_d = D[:, meds]
            assign = np.argmin(sub_d, axis=1)
            changed = False
            for c in range(k):
                members = np.flatnonzero(assign == c)
                if members.size == 0:
                    continue
                intra = D[np.ix_(members, members)]
                best_local = members[int(np.argmin(np.sum(intra, axis=1)))]
                if best_local != meds[c]:
                    meds[c] = best_local
                    changed = True
            if not changed:
                break

        # Phase 2: greedy PAM swap refinement (for moderate n where swaps are fast)
        sub_d = D[:, meds]
        assign = np.argmin(sub_d, axis=1)
        cost = float(np.sum(sub_d[np.arange(n), assign]))

        if n <= 350:
            for _ in range(max_swaps):
                med_set = set(int(m) for m in meds)
                non_meds = np.array([i for i in range(n) if i not in med_set], dtype=np.int64)
                if non_meds.size == 0:
                    break
                # Order 1st and 2nd nearest medoids for fast O(n) swap evaluation
                order_m = np.argsort(sub_d, axis=1)
                nearest = order_m[:, 0]
                d1 = sub_d[np.arange(n), nearest]
                d2 = sub_d[np.arange(n), order_m[:, 1]] if k > 1 else np.full(n, np.inf)

                best_delta = -1e-9
                best_pair: tuple[int, int] | None = None

                # Evaluate candidate swaps (cap non_meds sample if large for speed)
                cand_h = non_meds if non_meds.size <= 150 else rng.choice(non_meds, size=150, replace=False)
                for c_idx in range(k):
                    in_c = nearest == c_idx
                    d_alt = np.where(in_c, d2, d1)
                    # Vectorized cost for all candidates h simultaneously
                    d_to_h = D[:, cand_h]  # (n, H)
                    new_min = np.minimum(d_alt[:, None], d_to_h)
                    deltas = np.sum(new_min, axis=0) - cost
                    min_h_pos = int(np.argmin(deltas))
                    if float(deltas[min_h_pos]) < best_delta:
                        best_delta = float(deltas[min_h_pos])
                        best_pair = (c_idx, int(cand_h[min_h_pos]))

                if best_pair is None:
                    break
                c_idx, h_idx = best_pair
                meds[c_idx] = h_idx
                sub_d = D[:, meds]
                assign = np.argmin(sub_d, axis=1)
                cost = float(np.sum(sub_d[np.arange(n), assign]))

        return meds, assign, cost

    # Deterministic PAM BUILD start
    build_meds: list[int] = [int(np.argmin(np.sum(D, axis=1)))]
    min_d_curr = D[:, build_meds[0]].copy()
    for _ in range(1, k):
        gains = np.sum(np.maximum(min_d_curr[:, None] - D, 0.0), axis=0)
        gains[build_meds] = -1.0
        nxt = int(np.argmax(gains))
        build_meds.append(nxt)
        min_d_curr = np.minimum(min_d_curr, D[:, nxt])

    best_meds, best_assign, best_cost = _refine(np.asarray(build_meds, dtype=np.int64))

    # Optional random restarts
    n_extra = max(0, min(int(n_random_starts) - 1, 6))
    for _ in range(n_extra):
        init_m = rng.choice(n, size=k, replace=False)
        m_try, a_try, c_try = _refine(init_m)
        if c_try < best_cost:
            best_meds, best_assign, best_cost = m_try, a_try, c_try

    return best_meds, best_assign, best_cost


def _fit_single_kmedoids(
    X: np.ndarray,
    k: int,
    *,
    algorithm: str,
    distance: str,
    max_iter: int,
    n_init: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit K-Medoids using PAM or CLARA returning `(labels_1based, medoid_coords)`."""
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    metric = "cityblock" if (distance or "euclidean").lower() in ("manhattan", "cityblock") else "euclidean"
    use_clara = (algorithm or "pam").lower() == "clara" or n > 500

    if use_clara:
        sub_size = min(n, max(40 + 2 * k, 2 * k + 5))
        if sub_size >= n:
            use_clara = False

    if not use_clara:
        D = cdist(X, X, metric=metric)
        meds, assign, _ = _pam_from_distance_matrix(
            D, k, rng, n_random_starts=min(max(1, n_init), 5)
        )
        return assign + 1, X[meds].copy()

    # CLARA: draw random subsamples, run PAM on each, score full dataset
    n_samples = max(5, min(int(max_iter), 25))
    sub_size = min(n, max(40 + 2 * k, 2 * k + 5))
    best_cost = np.inf
    best_meds: np.ndarray | None = None
    best_assign: np.ndarray | None = None

    for _ in range(n_samples):
        sub_idx = rng.choice(n, size=sub_size, replace=False)
        X_sub = X[sub_idx]
        D_sub = cdist(X_sub, X_sub, metric=metric)
        local_meds, _, _ = _pam_from_distance_matrix(D_sub, k, rng, n_random_starts=1, max_swaps=20)
        global_meds = sub_idx[local_meds]
        d_full = cdist(X, X[global_meds], metric=metric)
        assign = np.argmin(d_full, axis=1)
        cost = float(np.sum(d_full[np.arange(n), assign]))
        if cost < best_cost:
            best_cost = cost
            best_meds = global_meds.copy()
            best_assign = assign.copy()

    assert best_meds is not None and best_assign is not None
    return best_assign + 1, X[best_meds].copy()


def _fit_single_kmeans_family(
    X: np.ndarray,
    k: int,
    *,
    centers_mode: str,
    algorithm: str,
    distance_mode: str,
    max_iter: int,
    n_init: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    mode = (centers_mode or "means").lower()
    if mode == "medians":
        return _fit_single_kmedians(X, k, max_iter=max_iter, n_init=n_init, seed=seed)
    if mode == "medoids":
        return _fit_single_kmedoids(
            X,
            k,
            algorithm=algorithm,
            distance=distance_mode,
            max_iter=max_iter,
            n_init=n_init,
            seed=seed,
        )
    # Default: K-Means
    sk_algo = "elkan" if (algorithm or "").lower() == "macqueen" else "lloyd"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = KMeans(
            n_clusters=k,
            n_init=max(1, min(int(n_init), 50)),
            max_iter=max(1, int(max_iter)),
            algorithm=sk_algo,
            random_state=int(seed),
        ).fit(X)
    return (km.labels_ + 1).astype(np.int64), np.asarray(km.cluster_centers_, dtype=np.float64)


@jasp.step(cache="auto")
def _step_fit_kmeans(
    X: np.ndarray,
    is_manual: bool,
    manual_k: int,
    max_k: int,
    opt_method: str,
    centers_mode: str,
    algorithm: str,
    distance_mode: str,
    max_iter: int,
    n_init: int,
    seed: int,
) -> dict[str, Any]:
    """Fit K-Means / K-Medians / K-Medoids with fixed or optimized K."""
    n = X.shape[0]
    n_uniq = int(np.unique(np.round(X, decimals=12), axis=0).shape[0])
    upper_k = max(2, min(n - 1, n_uniq))

    sweep: dict[str, Any] | None = None
    if is_manual:
        best_k = max(2, min(int(manual_k), upper_k))
        jasp.check_cancelled()
        labels, centroids = _fit_single_kmeans_family(
            X,
            best_k,
            centers_mode=centers_mode,
            algorithm=algorithm,
            distance_mode=distance_mode,
            max_iter=max_iter,
            n_init=n_init,
            seed=seed,
        )
    else:
        k_hi = max(2, min(int(max_k), upper_k))
        ks = list(range(2, k_hi + 1))
        wss_store: list[float | None] = []
        aic_store: list[float | None] = []
        bic_store: list[float | None] = []
        silh_store: list[float | None] = []
        fitted_by_k: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        with jasp.progress(f"Optimizing K-{centers_mode.title()}", total=len(ks)) as bar:
            for k in ks:
                jasp.check_cancelled()
                lbl_k, cen_k = _fit_single_kmeans_family(
                    X,
                    k,
                    centers_mode=centers_mode,
                    algorithm=algorithm,
                    distance_mode=distance_mode,
                    max_iter=max_iter,
                    n_init=n_init,
                    seed=seed + k,
                )
                fitted_by_k[k] = (lbl_k, cen_k)
                ss_k = _compute_cluster_ss_and_ic(X, lbl_k, k)
                avg_s, _ = _compute_silhouettes(X, lbl_k, list(range(1, k + 1)))
                wss_store.append(ss_k["twss"])
                aic_store.append(ss_k["aic"])
                bic_store.append(ss_k["bic"])
                silh_store.append(avg_s)
                bar.advance(1, message=f"Optimizing K-{centers_mode.title()} (K = {k})")

        best_k = _select_optimal_k(ks, aic_store, bic_store, silh_store, opt_method)
        labels, centroids = fitted_by_k[best_k]
        sweep = {
            "ks": ks,
            "wss": wss_store,
            "aic": aic_store,
            "bic": bic_store,
            "silhouette": silh_store,
            "max_k_eff": k_hi,
        }

    ss = _compute_cluster_ss_and_ic(X, labels, best_k)
    avg_silh, cl_silhs = _compute_silhouettes(X, labels, list(range(1, best_k + 1)))

    return {
        "labels": labels,
        "n_clusters": best_k,
        "n_noise": 0,
        "sizes": ss["sizes"],
        "wss": ss["wss"],
        "twss": ss["twss"],
        "tss": ss["tss"],
        "bss": ss["bss"],
        "r_squared": ss["r_squared"],
        "aic": ss["aic"],
        "bic": ss["bic"],
        "avg_silhouette": avg_silh,
        "cluster_silhouettes": cl_silhs,
        "centroids": centroids,
        "soft_memberships": None,
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Engine 6: Unsupervised Random Forest Proximity Clustering
# ---------------------------------------------------------------------------


def _rf_leaf_proximity(leaf_ids: np.ndarray) -> np.ndarray:
    """Fast exact `(n, n)` pairwise leaf co-occurrence proximity matrix via sparse `H @ H.T / T`."""
    n, n_trees = leaf_ids.shape
    max_per_tree = np.max(leaf_ids, axis=0) + 1
    offsets = np.zeros(n_trees, dtype=np.int64)
    if n_trees > 1:
        offsets[1:] = np.cumsum(max_per_tree[:-1])
    total_leaves = int(offsets[-1] + max_per_tree[-1])

    col_idx = (leaf_ids + offsets[None, :]).ravel()
    row_idx = np.repeat(np.arange(n, dtype=np.int64), n_trees)
    data = np.ones(row_idx.size, dtype=np.float32)
    H = csr_matrix((data, (row_idx, col_idx)), shape=(n, total_leaves))
    P = (H @ H.T).toarray().astype(np.float64) / float(n_trees)
    np.fill_diagonal(P, 1.0)
    return np.clip(P, 0.0, 1.0)


@jasp.step(cache="auto")
def _step_fit_random_forest(
    X: np.ndarray,
    is_manual: bool,
    manual_k: int,
    max_k: int,
    opt_method: str,
    n_trees: int,
    seed: int,
) -> dict[str, Any]:
    """Breiman / Shi & Horvath unsupervised RF proximity clustering + Ward.D2 cut."""
    jasp.check_cancelled()
    n, p = X.shape
    upper_k = max(2, n - 1)
    n_est = max(10, min(int(n_trees), 2000))
    rng = np.random.default_rng(seed)

    # Synthesize contrast data by independently permuting each column (Addcl1)
    X_syn = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
    X_comb = np.vstack([X, X_syn])
    y_comb = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])

    with jasp.progress("Fitting unsupervised Random Forest", total=3) as bar:
        rf = RandomForestClassifier(
            n_estimators=n_est,
            random_state=int(seed),
            n_jobs=1,
        ).fit(X_comb, y_comb)
        jasp.check_cancelled()
        bar.advance(1, message="Computing Random Forest proximity matrix")

        leaves = rf.apply(X)
        proximity = _rf_leaf_proximity(leaves)
        dissim = np.clip(1.0 - proximity, 0.0, 1.0)
        np.fill_diagonal(dissim, 0.0)
        d_cond = squareform(dissim, checks=False)
        Z = linkage(d_cond, method="ward")
        bar.advance(1, message="Clustering Random Forest proximity matrix")

        gini_importance = np.asarray(rf.feature_importances_, dtype=np.float64)

        def _cut(k: int) -> tuple[np.ndarray, int]:
            raw = fcluster(Z, t=k, criterion="maxclust")
            lbl = _remap_sequential_labels(raw)
            return lbl, int(np.max(lbl))

        sweep: dict[str, Any] | None = None
        if is_manual:
            req_k = max(2, min(int(manual_k), upper_k))
            labels, best_k = _cut(req_k)
        else:
            k_hi = max(2, min(int(max_k), upper_k))
            ks = list(range(2, k_hi + 1))
            wss_store: list[float | None] = []
            aic_store: list[float | None] = []
            bic_store: list[float | None] = []
            silh_store: list[float | None] = []
            cuts: dict[int, tuple[np.ndarray, int]] = {}

            for k in ks:
                jasp.check_cancelled()
                lbl_k, k_act = _cut(k)
                cuts[k] = (lbl_k, k_act)
                ss_k = _compute_cluster_ss_and_ic(X, lbl_k, k_act)
                avg_s, _ = _compute_silhouettes(X, lbl_k, list(range(1, k_act + 1)))
                wss_store.append(ss_k["twss"])
                aic_store.append(ss_k["aic"])
                bic_store.append(ss_k["bic"])
                silh_store.append(avg_s)

            chosen_k = _select_optimal_k(ks, aic_store, bic_store, silh_store, opt_method)
            labels, best_k = cuts[chosen_k]
            sweep = {
                "ks": ks,
                "wss": wss_store,
                "aic": aic_store,
                "bic": bic_store,
                "silhouette": silh_store,
                "max_k_eff": k_hi,
            }
        bar.advance(1)

    # Soft memberships from mean proximity to each cluster (matches Classic R lines 136-146)
    soft = np.zeros((n, best_k), dtype=np.float64)
    for c in range(1, best_k + 1):
        members = np.flatnonzero(labels == c)
        if members.size > 0:
            soft[:, c - 1] = np.mean(proximity[:, members], axis=1)
    row_totals = np.sum(soft, axis=1, keepdims=True)
    soft = soft / np.where(row_totals > 1e-15, row_totals, 1.0)

    ss = _compute_cluster_ss_and_ic(X, labels, best_k)
    avg_silh, cl_silhs = _compute_silhouettes(X, labels, list(range(1, best_k + 1)))

    return {
        "labels": labels,
        "n_clusters": best_k,
        "n_noise": 0,
        "sizes": ss["sizes"],
        "wss": ss["wss"],
        "twss": ss["twss"],
        "tss": ss["tss"],
        "bss": ss["bss"],
        "r_squared": ss["r_squared"],
        "aic": ss["aic"],
        "bic": ss["bic"],
        "avg_silhouette": avg_silh,
        "cluster_silhouettes": cl_silhs,
        "centroids": None,
        "soft_memberships": soft,
        "gini_importance": gini_importance,
        "sweep": sweep,
    }


@jasp.step(cache="auto")
def _step_rf_permutation_importance(
    X: np.ndarray,
    n_trees: int,
    n_permutations: int,
    seed: int,
) -> np.ndarray:
    """Compute permutation accuracy drop on the real-vs-synthetic RF discriminator."""
    n, p = X.shape
    rng = np.random.default_rng(seed)
    X_syn = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
    X_comb = np.vstack([X, X_syn])
    y_comb = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])

    # Cap trees for fast interactive permutation scoring while preserving seed fidelity
    n_est = max(10, min(int(n_trees), 100))
    B = max(1, min(int(n_permutations), 50))
    rf = RandomForestClassifier(n_estimators=n_est, random_state=int(seed), n_jobs=1).fit(
        X_comb, y_comb
    )
    base_acc = float(rf.score(X_comb, y_comb))

    perm_rng = np.random.default_rng(seed + 7919)
    imp = np.zeros(p, dtype=np.float64)
    X_work = X_comb.copy()
    for j in range(p):
        jasp.check_cancelled()
        orig_col = X_comb[:, j].copy()
        drops = np.empty(B, dtype=np.float64)
        for b in range(B):
            if b % 10 == 0:
                jasp.check_cancelled()
            X_work[:, j] = perm_rng.permutation(orig_col)
            drops[b] = base_acc - float(rf.score(X_work, y_comb))
        X_work[:, j] = orig_col
        imp[j] = float(np.mean(drops))
    return imp


# ---------------------------------------------------------------------------
# Shared Report Rendering (Summary, Tables, Plots, Exports)
# ---------------------------------------------------------------------------


def _make_footnotes(entries: list[tuple[str, str, jasp.FootnoteTarget | None]]) -> list[jasp.Footnote]:
    out: list[jasp.Footnote] = []
    for fid, text, target in entries:
        if target is None:
            out.append(jasp.Footnote(id=fid, text=text))
        else:
            out.append(jasp.Footnote(id=fid, text=text, target=target))
    return out


def _empty_clustering_report(method_title: str, message: str) -> jasp.Report:
    """Return a clean report with an empty Model Summary table and footnote."""
    report = jasp.Report()
    report.table(
        "model_summary",
        f"Model Summary: {method_title}",
        columns=[
            jasp.TableColumn(key="clusters", label="Clusters", type="int"),
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="r_squared", label="R²", type="number"),
            jasp.TableColumn(key="aic", label="AIC", type="number"),
            jasp.TableColumn(key="bic", label="BIC", type="number"),
            jasp.TableColumn(key="silhouette", label="Silhouette", type="number"),
        ],
        rows=[],
        footnotes=[jasp.Footnote(id="fn_unready", text=message)],
    )
    return report


def _build_cluster_label_strings(
    labels: np.ndarray,
    n_clusters: int,
    *,
    is_density: bool,
    n_noise: int,
) -> tuple[list[str], list[str]]:
    """Build per-observation string labels and deterministic ordered cluster levels."""
    if is_density:
        label_strs = ["Noisepoints" if int(v) == 0 else str(int(v)) for v in labels]
        order: list[str] = []
        if n_noise > 0:
            order.append("Noisepoints")
        order.extend(str(c) for c in range(1, n_clusters + 1))
        if not order:
            order = ["Noisepoints"]
        return label_strs, order

    label_strs = [str(int(v)) for v in labels]
    order = [str(c) for c in range(1, n_clusters + 1)]
    return label_strs, order


def _emit_shared_clustering_report(
    report: jasp.Report,
    prep: PreparedClusteringData,
    opts: _ClusteringOptions,
    fit: dict[str, Any],
    *,
    method_title: str,
    is_density: bool = False,
    show_centroids: bool = False,
    extra_summary_footnotes: list[tuple[str, str, jasp.FootnoteTarget | None]] | None = None,
    after_cluster_means_hook: Any | None = None,
    before_tsne_plot_hook: Any | None = None,
    after_density_plot_hook: Any | None = None,
) -> None:
    """Emit all shared Clustering tables, plots, method-specific hooks, and column exports."""
    labels = np.asarray(fit["labels"], dtype=np.int64)
    n_clusters = int(fit["n_clusters"])
    n_noise = int(fit.get("n_noise", 0))
    sizes: list[int] = list(fit["sizes"])
    wss: list[float] = list(fit["wss"])
    tss = float(fit["tss"])
    bss = float(fit["bss"])
    cluster_silhs: list[float] = list(fit["cluster_silhouettes"])
    centroids = fit.get("centroids")
    soft_memberships = fit.get("soft_memberships")
    sweep = fit.get("sweep")
    is_manual = is_density or opts.is_manual()
    seed = effective_seed(opts.set_seed, opts.seed)

    label_strs, cluster_order = _build_cluster_label_strings(
        labels, n_clusters, is_density=is_density, n_noise=n_noise
    )

    # Pre-fetch cached t-SNE if either plot or coordinate export is enabled (computed once!)
    need_tsne = bool(opts.tsne_cluster_plot) or (
        bool(opts.add_tsne_coordinates) and bool(opts.tsne_coordinates_column.strip())
    )
    tsne_res: dict[str, Any] | None = _step_compute_tsne(prep.X, seed) if need_tsne else None

    # 1. Model Summary table
    summary_fns: list[tuple[str, str, jasp.FootnoteTarget | None]] = []
    if not is_manual:
        crit_map = {"aic": "AIC", "bic": "BIC", "silhouette": "silhouette"}
        crit_label = crit_map.get(opts.model_optimization_method.lower(), "BIC")
        summary_fns.append(
            (
                "fn_opt",
                f"The model is optimized with respect to the {crit_label} value.",
                None,
            )
        )
        max_k_eff = sweep["max_k_eff"] if sweep is not None else opts.max_number_of_clusters
        if n_clusters == max_k_eff:
            summary_fns.append(
                (
                    "fn_max_k",
                    "The optimum number of clusters is the maximum number of clusters. "
                    "You might want to adjust the range of optimization.",
                    None,
                )
            )

    if extra_summary_footnotes:
        summary_fns.extend(extra_summary_footnotes)

    if not opts.scale_variables:
        summary_fns.append(("fn_unscaled", "The features in the model are unstandardized.", None))

    if prep.n_complete < prep.n_total_rows:
        n_dropped = prep.n_total_rows - prep.n_complete
        summary_fns.append(
            (
                "fn_missing",
                f"{n_dropped} observation(s) were excluded due to missing values.",
                None,
            )
        )

    if (
        opts.add_tsne_coordinates
        and opts.tsne_coordinates_column.strip()
        and tsne_res is not None
        and tsne_res["error"] is not None
    ):
        summary_fns.append(
            (
                "fn_tsne_err",
                f"The t-SNE coordinates could not be added to the data: {tsne_res['error']}",
                None,
            )
        )

    report.table(
        "model_summary",
        f"Model Summary: {method_title}",
        columns=[
            jasp.TableColumn(key="clusters", label="Clusters", type="int"),
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="r_squared", label="R²", type="number"),
            jasp.TableColumn(key="aic", label="AIC", type="number"),
            jasp.TableColumn(key="bic", label="BIC", type="number"),
            jasp.TableColumn(key="silhouette", label="Silhouette", type="number"),
        ],
        rows=[
            {
                "clusters": n_clusters,
                "n": prep.n_complete,
                "r_squared": _safe_float(fit["r_squared"]),
                "aic": _safe_float(fit["aic"]),
                "bic": _safe_float(fit["bic"]),
                "silhouette": _safe_float(fit["avg_silhouette"]),
            }
        ],
        footnotes=_make_footnotes(summary_fns),
    )

    # 2. Cluster Information table
    if opts.table_cluster_information:
        info_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="cluster", label="Cluster", type="string"),
            jasp.TableColumn(key="size", label="Size", type="int"),
            jasp.TableColumn(
                key="explained_prop",
                label="Explained proportion within-cluster heterogeneity",
                type="number",
            ),
        ]
        if opts.table_cluster_information_within_ss:
            info_cols.append(
                jasp.TableColumn(key="within_ss", label="Within sum of squares", type="number")
            )
        if opts.table_cluster_information_silhouette:
            info_cols.append(
                jasp.TableColumn(key="silhouette", label="Silhouette score", type="number")
            )
        include_centroids = (
            show_centroids
            and opts.table_cluster_information_centroids
            and centroids is not None
        )
        if include_centroids:
            for j, fname in enumerate(prep.predictor_names):
                info_cols.append(
                    jasp.TableColumn(key=f"center_{j}", label=f"Center {fname}", type="number")
                )

        total_wss = float(sum(wss))
        info_rows: list[dict[str, Any]] = []

        if is_density and n_noise > 0:
            noise_row: dict[str, Any] = {
                "cluster": "Noisepoints",
                "size": n_noise,
                "explained_prop": 0.0 if total_wss > 1e-15 else None,
            }
            if opts.table_cluster_information_within_ss:
                noise_row["within_ss"] = 0.0
            if opts.table_cluster_information_silhouette:
                noise_row["silhouette"] = 0.0
            info_rows.append(noise_row)

        for c_idx in range(n_clusters):
            w_val = float(wss[c_idx]) if c_idx < len(wss) else 0.0
            prop_val = (w_val / total_wss) if total_wss > 1e-15 else 0.0
            row_d: dict[str, Any] = {
                "cluster": str(c_idx + 1),
                "size": int(sizes[c_idx]) if c_idx < len(sizes) else 0,
                "explained_prop": _safe_float(prop_val),
            }
            if opts.table_cluster_information_within_ss:
                row_d["within_ss"] = _safe_float(w_val)
            if opts.table_cluster_information_silhouette:
                s_val = cluster_silhs[c_idx] if c_idx < len(cluster_silhs) else 0.0
                row_d["silhouette"] = _safe_float(s_val)
            if include_centroids and centroids is not None and c_idx < centroids.shape[0]:
                for j in range(len(prep.predictor_names)):
                    row_d[f"center_{j}"] = _safe_float(centroids[c_idx, j])
            info_rows.append(row_d)

        info_fns: list[tuple[str, str, jasp.FootnoteTarget | None]] = []
        if opts.table_cluster_information_between_ss:
            info_fns.append(
                (
                    "fn_bss",
                    f"The Between Sum of Squares of the {n_clusters} cluster model is {bss:.2f}.",
                    None,
                )
            )
        if opts.table_cluster_information_total_ss:
            info_fns.append(
                (
                    "fn_tss",
                    f"The Total Sum of Squares of the {n_clusters} cluster model is {tss:.2f}.",
                    None,
                )
            )

        report.table(
            "cluster_information",
            "Cluster Information",
            columns=info_cols,
            rows=info_rows,
            footnotes=_make_footnotes(info_fns),
        )

    # 3. Evaluation Metrics table (`validationMeasures`)
    if opts.validation_measures:
        vm = _step_compute_validation_metrics(prep.X, labels)
        vm_rows = [
            {"metric": "Maximum diameter", "value": vm["max_diameter"]},
            {"metric": "Minimum separation", "value": vm["min_separation"]},
            {"metric": "Pearson's γ", "value": vm["pearson_gamma"]},
            {"metric": "Dunn index", "value": vm["dunn"]},
            {"metric": "Entropy", "value": vm["entropy"]},
            {"metric": "Calinski-Harabasz index", "value": vm["calinski_harabasz"]},
        ]
        vm_fns: list[tuple[str, str, jasp.FootnoteTarget | None]] = []
        if vm["computable"]:
            vm_fns.append(("fn_euclid", "All metrics are based on the Euclidean distance.", None))
            if vm["subsampled"]:
                vm_fns.append(
                    (
                        "fn_sub",
                        "Pairwise distance metrics were computed on a stratified subsample of 1,500 observations.",
                        None,
                    )
                )
        else:
            vm_fns.append(
                (
                    "fn_one_cluster",
                    "Evaluation metrics cannot be computed when there is only 1 cluster."
                    if vm["n_clusters"] == 1
                    else "Evaluation metrics cannot be computed with fewer than 2 clusters.",
                    None,
                )
            )
        report.table(
            "validation_measures",
            "Evaluation Metrics",
            columns=[
                jasp.TableColumn(key="metric", label="Metric", type="string"),
                jasp.TableColumn(key="value", label="Value", type="number"),
            ],
            rows=vm_rows,
            footnotes=_make_footnotes(vm_fns),
        )

    # 4. Cluster Means table (`tableClusterMeans`) — Mean and SD per feature
    if opts.table_cluster_means:
        cm_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="cluster", label="", type="string"),
        ]
        for j, fname in enumerate(prep.predictor_names):
            cm_cols.append(
                jasp.TableColumn(key=f"mean_{j}", label="Mean", type="number", overtitle=fname)
            )
            cm_cols.append(
                jasp.TableColumn(key=f"sd_{j}", label="SD", type="number", overtitle=fname)
            )

        cm_rows: list[dict[str, Any]] = []
        ordered_int_clusters: list[tuple[int, str]] = []
        if is_density and n_noise > 0:
            ordered_int_clusters.append((0, "Noisepoints"))
        for c in range(1, n_clusters + 1):
            ordered_int_clusters.append((c, f"Cluster {c}"))

        for cid, clbl in ordered_int_clusters:
            sub_X = prep.X[labels == cid]
            row_m: dict[str, Any] = {"cluster": clbl}
            for j in range(len(prep.predictor_names)):
                if sub_X.shape[0] > 0:
                    row_m[f"mean_{j}"] = _safe_float(np.mean(sub_X[:, j]))
                    row_m[f"sd_{j}"] = (
                        _safe_float(np.std(sub_X[:, j], ddof=1)) if sub_X.shape[0] > 1 else None
                    )
                else:
                    row_m[f"mean_{j}"] = None
                    row_m[f"sd_{j}"] = None
            cm_rows.append(row_m)

        report.table(
            "table_cluster_means",
            "Cluster Means",
            columns=cm_cols,
            rows=cm_rows,
        )

    # Method-specific tables hook (e.g., Model Parameters, RF Feature Importance)
    if after_cluster_means_hook is not None:
        after_cluster_means_hook()

    # 5. Elbow Method Plot (when optimized)
    if opts.elbow_method_plot and not is_manual and sweep is not None:
        ks = sweep["ks"]
        series_map: dict[str, tuple[list[float], list[float]]] = {}
        for s_title, s_key in (("WSS", "wss"), ("AIC", "aic"), ("BIC", "bic")):
            vals = sweep[s_key]
            xs_v = [float(k) for k, v in zip(ks, vals) if v is not None and np.isfinite(v)]
            ys_v = [float(v) for v in vals if v is not None and np.isfinite(v)]
            if xs_v:
                series_map[s_title] = (xs_v, ys_v)
        if series_map:
            crit_map = {"aic": "AIC", "bic": "BIC", "silhouette": "Silhouette"}
            crit_lbl = crit_map.get(opts.model_optimization_method.lower(), "BIC")
            elbow_chart = plot_line_curve(
                series_map,
                x_title="Number of Clusters",
                y_title="Value",
                legend_title="Criterion",
                show_points=True,
                optimal_x=float(n_clusters),
                optimal_label=f"Optimal {crit_lbl} (K = {n_clusters})",
            )
            report.plot("elbow_method_plot", "Elbow Method Plot", elbow_chart)

    # Method-specific pre-tSNE plot hook (e.g., DBSCAN k-distance plot)
    if before_tsne_plot_hook is not None:
        before_tsne_plot_hook()

    # 6. t-SNE Cluster Plot
    if opts.tsne_cluster_plot and tsne_res is not None:
        if tsne_res["coords"] is not None:
            tsne_chart = plot_cluster_tsne(
                tsne_res["coords"],
                label_strs,
                cluster_order=cluster_order,
                row_ids=prep.complete_base_row_ids.tolist(),
                show_labels=opts.tsne_cluster_plot_labels,
                show_legend=opts.tsne_cluster_plot_legend,
            )
            report.plot("tsne_cluster_plot", "t-SNE Cluster Plot", tsne_chart)
        else:
            report.callout(
                "tsne_cluster_plot_note",
                str(tsne_res["error"]),
                level="warning",
                title="t-SNE Cluster Plot",
            )

    # 7. Cluster Matrix Plot
    if opts.matrix_plot and len(prep.predictor_names) >= 2:
        mat_chart = plot_cluster_matrix(
            prep.X,
            label_strs,
            prep.predictor_names,
            cluster_order=cluster_order,
            add_ellipse=opts.add_ellips,
            row_ids=prep.complete_base_row_ids.tolist(),
        )
        report.plot("matrix_plot", "Cluster Matrix Plot", mat_chart)

    # 8. Cluster Mean Plot(s)
    if opts.cluster_mean_plot:
        mean_charts = plot_cluster_means(
            prep.X,
            label_strs,
            prep.predictor_names,
            cluster_order=cluster_order,
            bar_plot=opts.cluster_mean_plot_bar_plot,
            single_figure=opts.cluster_mean_plot_single_figure,
        )
        for pid, title, ch in mean_charts:
            report.plot(f"plot_{pid}", title, ch)

    # 9. Cluster Density Plot(s)
    if opts.cluster_density_plot:
        dens_charts = plot_cluster_densities(
            prep.X,
            label_strs,
            prep.predictor_names,
            cluster_order=cluster_order,
            single_figure=opts.cluster_density_plot_single_figure,
        )
        for pid, title, ch in dens_charts:
            report.plot(f"plot_{pid}", title, ch)

    # Method-specific trailing plot hook (e.g., Hierarchical dendrogram)
    if after_density_plot_hook is not None:
        after_density_plot_hook()

    # 10. Column Exports (`report.output_column`)
    rids = prep.complete_base_row_ids.tolist()

    if opts.add_predictions and opts.predictions_column.strip():
        col_name = jasp.decode(opts.predictions_column.strip())
        report.output_column(
            "predictions",
            name=col_name,
            values=label_strs,
            row_ids=rids,
            column_type="nominal",
            levels=cluster_order,
            description=f"Predicted cluster membership from {method_title}.",
        )

    if (
        opts.add_soft_memberships
        and opts.soft_memberships_column.strip()
        and soft_memberships is not None
    ):
        soft_arr = np.asarray(soft_memberships, dtype=np.float64)
        prefix = jasp.decode(opts.soft_memberships_column.strip())
        for c_idx in range(soft_arr.shape[1]):
            report.output_column(
                f"soft_membership_{c_idx + 1}",
                name=f"{prefix}_{c_idx + 1}",
                values=[float(v) for v in soft_arr[:, c_idx]],
                row_ids=rids,
                column_type="scale",
                description=f"Soft membership / posterior probability for cluster {c_idx + 1} ({method_title}).",
            )

    if (
        opts.add_tsne_coordinates
        and opts.tsne_coordinates_column.strip()
        and tsne_res is not None
        and tsne_res["coords"] is not None
    ):
        coords = np.asarray(tsne_res["coords"], dtype=np.float64)
        prefix = jasp.decode(opts.tsne_coordinates_column.strip())
        report.output_column(
            "tsne_1",
            name=f"{prefix}_1",
            values=[float(v) for v in coords[:, 0]],
            row_ids=rids,
            column_type="scale",
            description="t-SNE dimension 1 coordinate.",
        )
        report.output_column(
            "tsne_2",
            name=f"{prefix}_2",
            values=[float(v) for v in coords[:, 1]],
            row_ids=rids,
            column_type="scale",
            description="t-SNE dimension 2 coordinate.",
        )


def _prepare_clustering_data_safe(
    data: jasp.Dataset,
    opts: _ClusteringOptions,
) -> PreparedClusteringData:
    """Project, clean, and optionally Z-score scale numeric clustering features.

    Handles both `jasp-table-v3` view manifests (where `base_row_ids()` returns base row IDs)
    and plain dataset manifests (where `base_row_ids()` returns `None`).
    """
    pred_toks = [c for c in opts.predictors if c]
    if len(pred_toks) < 2:
        raise ValueError("Please provide at least 2 features.")

    sub = data.select(pred_toks)
    df = sub.to_polars()
    n_total = df.height
    raw_rids = sub.base_row_ids()
    base_rids = (
        np.arange(n_total, dtype=np.int64)
        if raw_rids is None
        else np.asarray(raw_rids, dtype=np.int64)
    )
    pred_disps = [data.display_name(c) for c in pred_toks]

    cols: list[np.ndarray] = []
    mask = np.ones(n_total, dtype=bool)
    for tok in pred_toks:
        arr = df.get_column(tok).cast(pl.Float64).to_numpy()
        mask &= np.isfinite(arr)
        cols.append(arr)

    keep = np.flatnonzero(mask)
    if keep.size < 3:
        raise ValueError(
            f"Not enough complete observations ({keep.size}) after removing missing values (need at least 3)."
        )

    X_raw = np.column_stack([c[keep] for c in cols]).astype(np.float64)
    if opts.scale_variables:
        means = np.mean(X_raw, axis=0)
        stds = np.std(X_raw, axis=0, ddof=1)
        stds = np.where(np.isfinite(stds) & (stds > 1e-12), stds, 1.0)
        X = (X_raw - means) / stds
    else:
        X = X_raw.copy()

    return PreparedClusteringData(
        predictor_tokens=pred_toks,
        predictor_names=pred_disps,
        n_total_rows=n_total,
        n_complete=int(keep.size),
        complete_base_row_ids=base_rids[keep],
        X=X,
        X_raw=X_raw,
        scaled=opts.scale_variables,
    )


def _prepare_or_empty(
    data: jasp.Dataset,
    opts: _ClusteringOptions,
    method_title: str,
) -> tuple[PreparedClusteringData | None, jasp.Report | None]:
    pred_toks = [c for c in opts.predictors if c]
    if len(pred_toks) < 2:
        return None, _empty_clustering_report(method_title, "Please provide at least 2 features.")
    try:
        prep = _prepare_clustering_data_safe(data, opts)
    except ValueError as exc:
        return None, _empty_clustering_report(method_title, str(exc))
    return prep, None


# ---------------------------------------------------------------------------
# Public `@jasp.analysis` Entrypoints (6 Clustering Analyses)
# ---------------------------------------------------------------------------


@jasp.analysis("mlClusteringDensityBased")
def ml_clustering_density_based(
    data: jasp.Dataset,
    opts: DensityBasedClusteringOptions,
) -> jasp.Report:
    """Density-Based Clustering (DBSCAN)."""
    method_title = "Density-Based Clustering"
    prep, empty = _prepare_or_empty(data, opts, method_title)
    if empty is not None or prep is None:
        return empty if empty is not None else _empty_clustering_report(method_title, "Please provide at least 2 features.")

    dist_mode = _normalize_dbscan_distance(opts.distance)
    fit = _step_fit_dbscan(
        prep.X,
        float(opts.epsilon_neighborhood_size),
        int(opts.min_core_points),
        dist_mode,
    )

    extra_fns: list[tuple[str, str, jasp.FootnoteTarget | None]] = []
    if fit["zero_mark"]:
        extra_fns.append(
            (
                "fn_zero_clusters",
                "The model contains 0 clusters and only Noisepoints, we advise to change "
                "'Epsilon neighborhood size' and 'Min. core points' parameters under 'Training parameters'.",
                jasp.FootnoteTarget(col="clusters"),
            )
        )
    if fit["one_mark"]:
        extra_fns.append(
            (
                "fn_one_cluster_dbscan",
                "The model contains 1 cluster and no Noisepoints. You may want to change "
                "'Epsilon neighborhood size' and 'Min. core points' parameters under 'Training parameters'.",
                jasp.FootnoteTarget(col="clusters"),
            )
        )

    report = jasp.Report()

    def _emit_kdist() -> None:
        if not opts.k_distance_plot:
            return
        kd = _step_dbscan_kdist(prep.X, int(opts.min_core_points), dist_mode)
        if kd["sorted_dists"].size >= 2:
            chart = _plot_k_distance(
                kd["sorted_dists"],
                k_used=int(kd["k_used"]),
                eps=float(opts.epsilon_neighborhood_size),
                knee_y=kd["knee_y"],
            )
            report.plot("k_distance_plot", "K-Distance Plot", chart)

    _emit_shared_clustering_report(
        report,
        prep,
        opts,
        fit,
        method_title=method_title,
        is_density=True,
        show_centroids=False,
        extra_summary_footnotes=extra_fns,
        before_tsne_plot_hook=_emit_kdist,
    )
    return report


@jasp.analysis("mlClusteringFuzzyCMeans")
def ml_clustering_fuzzy_c_means(
    data: jasp.Dataset,
    opts: FuzzyCMeansClusteringOptions,
) -> jasp.Report:
    """Fuzzy C-Means Clustering (vectorized Bezdek FCM)."""
    method_title = "Fuzzy C-Means Clustering"
    prep, empty = _prepare_or_empty(data, opts, method_title)
    if empty is not None or prep is None:
        return empty if empty is not None else _empty_clustering_report(method_title, "Please provide at least 2 features.")

    seed = effective_seed(opts.set_seed, opts.seed)
    fit = _step_fit_fuzzy_cmeans(
        prep.X,
        opts.is_manual(),
        int(opts.manual_number_of_clusters),
        int(opts.max_number_of_clusters),
        str(opts.model_optimization_method),
        int(opts.max_number_iterations),
        float(opts.fuzziness_parameter),
        seed,
    )

    report = jasp.Report()
    _emit_shared_clustering_report(
        report,
        prep,
        opts,
        fit,
        method_title=method_title,
        is_density=False,
        show_centroids=True,
    )
    return report


@jasp.analysis("mlClusteringHierarchical")
def ml_clustering_hierarchical(
    data: jasp.Dataset,
    opts: HierarchicalClusteringOptions,
) -> jasp.Report:
    """Hierarchical Clustering (SciPy linkage + fcluster + dendrogram)."""
    method_title = "Hierarchical Clustering"
    prep, empty = _prepare_or_empty(data, opts, method_title)
    if empty is not None or prep is None:
        return empty if empty is not None else _empty_clustering_report(method_title, "Please provide at least 2 features.")

    dist_mode = _normalize_hierarchical_distance(opts.distance)
    fit = _step_fit_hierarchical(
        prep.X,
        opts.is_manual(),
        int(opts.manual_number_of_clusters),
        int(opts.max_number_of_clusters),
        str(opts.model_optimization_method),
        dist_mode,
        str(opts.linkage),
    )

    report = jasp.Report()

    def _emit_dendrogram() -> None:
        if not opts.dendrogram:
            return
        Z = fit.get("linkage_matrix")
        if Z is not None and Z.shape[0] >= 2:
            chart = plot_dendrogram(Z, n_clusters=int(fit["n_clusters"]))
            report.plot("dendrogram", "Dendrogram", chart)

    _emit_shared_clustering_report(
        report,
        prep,
        opts,
        fit,
        method_title=method_title,
        is_density=False,
        show_centroids=False,
        after_density_plot_hook=_emit_dendrogram,
    )
    return report


@jasp.analysis("mlClusteringModelBased")
def ml_clustering_model_based(
    data: jasp.Dataset,
    opts: ModelBasedClusteringOptions,
) -> jasp.Report:
    """Model-Based Clustering (Gaussian Mixture Model)."""
    method_title = "Model-Based Clustering"
    prep, empty = _prepare_or_empty(data, opts, method_title)
    if empty is not None or prep is None:
        return empty if empty is not None else _empty_clustering_report(method_title, "Please provide at least 2 features.")

    seed = effective_seed(opts.set_seed, opts.seed)
    try:
        fit = _step_fit_model_based(
            prep.X,
            opts.is_manual(),
            int(opts.manual_number_of_clusters),
            int(opts.max_number_of_clusters),
            str(opts.model_optimization_method),
            str(opts.model_name),
            int(opts.max_number_iterations),
            seed,
        )
    except ValueError as exc:
        return _empty_clustering_report(method_title, str(exc))

    cov_type = str(fit["covariance_type"])
    req_model = str(fit["requested_model"])
    mclust_code, cov_desc = _SKLEARN_COV_DESCRIPTIONS.get(
        cov_type, ("VVV", "ellipsoidal with varying volume, shape, and orientation")
    )
    if req_model.lower() == "auto" or req_model == mclust_code:
        cov_fn = f"The model is {cov_desc} (Gaussian mixture covariance type: {cov_type})."
    else:
        cov_fn = (
            f"The model is {cov_desc} (fitted with Gaussian mixture covariance type '{cov_type}' "
            f"for requested model {req_model})."
        )

    report = jasp.Report()

    def _emit_model_parameters() -> None:
        if not opts.table_model_parameters:
            return
        k = int(fit["n_clusters"])
        weights = np.asarray(fit["gmm_weights"], dtype=np.float64)
        means = np.asarray(fit["gmm_means"], dtype=np.float64)
        variances = np.asarray(fit["gmm_variances"], dtype=np.float64)
        cov_mats: list[np.ndarray] = fit["gmm_covariances"]

        children: list[jasp.ResultNode] = []

        # 1. Mixing proportions
        children.append(
            jasp.TableNode(
                id="model_parameters_mixing",
                title="Mixing Probabilities",
                columns=[
                    jasp.TableColumn(key="component", label="Component", type="string"),
                    jasp.TableColumn(key="prob", label="Mixing probability", type="number"),
                ],
                rows=[
                    {"component": f"Component {c + 1}", "prob": _safe_float(weights[c])}
                    for c in range(k)
                ],
            )
        )

        # 2. Component means per feature
        feat_cols = [jasp.TableColumn(key="component", label="Component", type="string")] + [
            jasp.TableColumn(key=f"f_{j}", label=fname, type="number")
            for j, fname in enumerate(prep.predictor_names)
        ]
        mean_rows = []
        var_rows = []
        for c in range(k):
            mr: dict[str, Any] = {"component": f"Component {c + 1}"}
            vr: dict[str, Any] = {"component": f"Component {c + 1}"}
            for j in range(len(prep.predictor_names)):
                mr[f"f_{j}"] = _safe_float(means[c, j])
                vr[f"f_{j}"] = _safe_float(variances[c, j])
            mean_rows.append(mr)
            var_rows.append(vr)

        children.append(
            jasp.TableNode(
                id="model_parameters_means",
                title="Component Means",
                columns=feat_cols,
                rows=mean_rows,
            )
        )

        # 3. Component variances per feature
        children.append(
            jasp.TableNode(
                id="model_parameters_variances",
                title="Component Variances",
                columns=feat_cols,
                rows=var_rows,
            )
        )

        # 4. Covariance matrices for full / tied models when compact (p <= 8)
        p_dim = len(prep.predictor_names)
        if cov_type in ("full", "tied") and p_dim <= 8:
            cov_cols = [jasp.TableColumn(key="feature", label="", type="string")] + [
                jasp.TableColumn(key=f"f_{j}", label=fname, type="number")
                for j, fname in enumerate(prep.predictor_names)
            ]
            n_mats = 1 if cov_type == "tied" else k
            for c in range(n_mats):
                mat = cov_mats[c]
                c_rows = []
                for i, fname_i in enumerate(prep.predictor_names):
                    cr: dict[str, Any] = {"feature": fname_i}
                    for j in range(p_dim):
                        cr[f"f_{j}"] = _safe_float(mat[i, j])
                    c_rows.append(cr)
                mat_title = (
                    "Shared Covariance Matrix"
                    if cov_type == "tied"
                    else f"Covariance Matrix for Component {c + 1}"
                )
                children.append(
                    jasp.TableNode(
                        id=f"model_parameters_cov_{c + 1}",
                        title=mat_title,
                        columns=cov_cols,
                        rows=c_rows,
                    )
                )

        report.section("model_parameters", "Estimated Model Parameters", children)

    _emit_shared_clustering_report(
        report,
        prep,
        opts,
        fit,
        method_title=method_title,
        is_density=False,
        show_centroids=False,
        extra_summary_footnotes=[("fn_gmm_cov", cov_fn, None)],
        after_cluster_means_hook=_emit_model_parameters,
    )
    return report


@jasp.analysis("mlClusteringKMeans")
def ml_clustering_kmeans(
    data: jasp.Dataset,
    opts: KMeansClusteringOptions,
) -> jasp.Report:
    """Neighborhood-Based Clustering (K-Means, K-Medians, K-Medoids PAM/CLARA)."""
    centers_low = (opts.centers or "means").strip().lower()
    title_map = {
        "means": "K-Means Clustering",
        "medians": "K-Medians Clustering",
        "medoids": "K-Medoids Clustering",
    }
    method_title = title_map.get(centers_low, "K-Means Clustering")
    prep, empty = _prepare_or_empty(data, opts, method_title)
    if empty is not None or prep is None:
        return empty if empty is not None else _empty_clustering_report(method_title, "Please provide at least 2 features.")

    seed = effective_seed(opts.set_seed, opts.seed)
    fit = _step_fit_kmeans(
        prep.X,
        opts.is_manual(),
        int(opts.manual_number_of_clusters),
        int(opts.max_number_of_clusters),
        str(opts.model_optimization_method),
        centers_low,
        str(opts.algorithm),
        str(opts.distance),
        int(opts.max_number_iterations),
        int(opts.no_of_random_sets),
        seed,
    )

    report = jasp.Report()
    _emit_shared_clustering_report(
        report,
        prep,
        opts,
        fit,
        method_title=method_title,
        is_density=False,
        show_centroids=True,
    )
    return report


@jasp.analysis("mlClusteringRandomForest")
def ml_clustering_random_forest(
    data: jasp.Dataset,
    opts: RandomForestClusteringOptions,
) -> jasp.Report:
    """Random Forest Clustering (unsupervised RF proximity + Ward.D2 clustering)."""
    method_title = "Random Forest Clustering"
    prep, empty = _prepare_or_empty(data, opts, method_title)
    if empty is not None or prep is None:
        return empty if empty is not None else _empty_clustering_report(method_title, "Please provide at least 2 features.")

    seed = effective_seed(opts.set_seed, opts.seed)
    fit = _step_fit_random_forest(
        prep.X,
        opts.is_manual(),
        int(opts.manual_number_of_clusters),
        int(opts.max_number_of_clusters),
        str(opts.model_optimization_method),
        int(opts.number_of_trees),
        seed,
    )

    report = jasp.Report()

    def _emit_feature_importance() -> None:
        if not opts.feature_importance_table:
            return
        gini = np.asarray(fit["gini_importance"], dtype=np.float64)
        n_perm = max(1, int(opts.feature_importance_permutations))
        perm_imp = _step_rf_permutation_importance(
            prep.X,
            int(opts.number_of_trees),
            n_perm,
            seed,
        )
        order = np.argsort(-gini)
        fi_rows = [
            {
                "feature": prep.predictor_names[int(idx)],
                "gini": _safe_float(gini[int(idx)]),
                "perm": _safe_float(perm_imp[int(idx)]),
            }
            for idx in order
        ]
        report.table(
            "feature_importance",
            "Feature Importance",
            columns=[
                jasp.TableColumn(key="feature", label="Feature", type="string"),
                jasp.TableColumn(key="gini", label="Mean decrease in Gini", type="number"),
                jasp.TableColumn(key="perm", label="Mean decrease in accuracy", type="number"),
            ],
            rows=fi_rows,
            footnotes=[
                jasp.Footnote(
                    id="fn_rf_fi",
                    text=(
                        f"Mean decrease in Gini is computed from the unsupervised Random Forest "
                        f"real-vs-synthetic discriminator; mean decrease in accuracy is based on "
                        f"{min(n_perm, 50)} permutations."
                    ),
                )
            ],
        )

    _emit_shared_clustering_report(
        report,
        prep,
        opts,
        fit,
        method_title=method_title,
        is_density=False,
        show_centroids=False,
        after_cluster_means_hook=_emit_feature_importance,
    )
    return report


__all__ = [
    "DensityBasedClusteringOptions",
    "FuzzyCMeansClusteringOptions",
    "HierarchicalClusteringOptions",
    "KMeansClusteringOptions",
    "ModelBasedClusteringOptions",
    "RandomForestClusteringOptions",
    "ml_clustering_density_based",
    "ml_clustering_fuzzy_c_means",
    "ml_clustering_hierarchical",
    "ml_clustering_kmeans",
    "ml_clustering_model_based",
    "ml_clustering_random_forest",
]
