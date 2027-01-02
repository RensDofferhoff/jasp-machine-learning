"""Shared QML option models, data preprocessing, evaluation metrics, and report helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Literal

import numpy as np
import polars as pl
from pydantic import Field
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors

import jasp
from jasp_stats import safe_corrcoef_pair, safe_mean, safe_mean_and_std, safe_std

from ._model_artifact import (
    TrainedModelArtifact,
    emit_trained_model_dataset,
    fit_feature_schema,
    predict_from_estimator,
    sample_background_rows,
    transform_raw_dataframe,
)


# ---------------------------------------------------------------------------
# QML envelope unwrapping helpers
# ---------------------------------------------------------------------------


def coerce_percent_fraction(val: Any, default: float = 0.20) -> float:
    """Normalize JASP `PercentField` values (accepts both 20 and 0.20) and clamp into `[0.05, 0.95]`."""
    return float(np.clip(jasp.qml.normalize_proportion(val, default), 0.05, 0.95))


def coerce_layers(val: Any) -> list[int]:
    """Coerce QML `ComponentsList` `layers` (e.g., `[{'nodes': 5}]` or `[5, 3]`) into `list[int]`."""
    val = jasp.qml.unwrap_qml(val)
    if not val:
        return [1]
    if isinstance(val, (int, float)):
        return [max(1, int(val))]
    out: list[int] = []
    if isinstance(val, list):
        for item in val:
            if isinstance(item, dict):
                n = item.get("nodes", 1)
                out.append(max(1, int(float(jasp.qml.unwrap_qml(n)))))
            else:
                try:
                    out.append(max(1, int(float(item))))
                except (TypeError, ValueError):
                    pass
    return out or [1]


def effective_seed(set_seed: bool, seed: int) -> int:
    """Deterministic seed (uses `seed` when `setSeed=True`, or 42 for reproducible default)."""
    return int(seed) if set_seed else 42


# ---------------------------------------------------------------------------
# Shared Pydantic Option Base Models
# ---------------------------------------------------------------------------


class BaseMLOptions(jasp.OptionsModel):
    """Base options shared by all Machine Learning analyses."""

    predictors: jasp.QmlVars = Field(default_factory=list)
    scale_variables: jasp.QmlBool = True
    set_seed: jasp.QmlBool = False
    seed: jasp.QmlInt = 1

    # ExportResults.qml shared controls
    add_predictions: jasp.QmlBool = False
    predictions_column: jasp.QmlStr = ""
    add_probabilities: jasp.QmlBool = False
    add_soft_memberships: jasp.QmlBool = False
    soft_memberships_column: jasp.QmlStr = ""
    add_tsne_coordinates: jasp.QmlBool = False
    tsne_coordinates_column: jasp.QmlStr = ""
    save_model: jasp.QmlBool = False
    save_model_title: jasp.QmlStr = ""

    # Common radio/model optimization control
    model_optimization: jasp.QmlStr = "optimized"
    manual: jasp.QmlBool = False
    optimized: jasp.QmlBool = False


class SupervisedBaseOptions(BaseMLOptions):
    """Shared options for all 17 supervised Regression & Classification analyses."""

    target: jasp.QmlVar = ""

    # DataSplit.qml
    holdout_data: jasp.QmlStr = "holdoutManual"
    holdout_manual: jasp.QmlBool = True
    test_data_manual: jasp.QmlFloat = 20.0
    add_indicator: jasp.QmlBool = False
    test_indicator_column: jasp.QmlStr = ""
    test_set_indicator: jasp.QmlBool = False
    test_set_indicator_variable: jasp.QmlVar = ""
    model_valid: jasp.QmlStr = "validationManual"
    validation_manual: jasp.QmlBool = True
    validation_data_manual: jasp.QmlFloat = 20.0
    validation_k_fold: jasp.QmlBool = False
    no_of_folds: jasp.QmlInt = 5
    validation_leave_one_out: jasp.QmlBool = False

    # Shared tables & plots
    validation_measures: jasp.QmlBool = False
    feature_importance_table: jasp.QmlBool = False
    feature_importance_permutations: jasp.QmlInt = 50
    table_shap: jasp.QmlBool = False
    from_index: jasp.QmlInt = 1
    to_index: jasp.QmlInt = 5
    data_split_plot: jasp.QmlBool = False

    def test_fraction(self) -> float:
        return coerce_percent_fraction(self.test_data_manual, 0.20)

    def validation_fraction(self) -> float:
        return coerce_percent_fraction(self.validation_data_manual, 0.20)


class RegressionBaseOptions(SupervisedBaseOptions):
    """Shared options for all 8 supervised Regression analyses."""

    target: jasp.QmlVar = jasp.Var(min_numeric_levels=1)
    predicted_performance_plot: jasp.QmlBool = False


class ClassificationBaseOptions(SupervisedBaseOptions):
    """Shared options for all 9 supervised Classification analyses."""

    target: jasp.QmlVar = jasp.Var(min_levels=2)
    confusion_table: jasp.QmlBool = False
    confusion_proportions: jasp.QmlBool = False
    confusion_transpose: jasp.QmlBool = False
    class_proportions_table: jasp.QmlBool = False
    roc_curve: jasp.QmlBool = False
    andrews_curve: jasp.QmlBool = False
    decision_boundary: jasp.QmlBool = False
    legend_shown: jasp.QmlBool = True
    points_shown: jasp.QmlBool = True


class ClusteringBaseOptions(BaseMLOptions):
    """Shared options for all 6 unsupervised Clustering analyses."""

    predictors: jasp.QmlVars = jasp.Vars(min_numeric_levels=1)
    manual_number_of_clusters: jasp.QmlInt = 3
    model_optimization_method: jasp.QmlStr = "bic"
    max_number_of_clusters: jasp.QmlInt = 10

    # Common clustering tables
    table_cluster_information: jasp.QmlBool = False
    table_cluster_information_within_ss: jasp.QmlBool = Field(
        default=True, alias="tableClusterInformationWithinSumOfSquares"
    )
    table_cluster_information_silhouette: jasp.QmlBool = Field(
        default=True, alias="tableClusterInformationSilhouetteScore"
    )
    table_cluster_information_centroids: jasp.QmlBool = False
    table_cluster_information_between_ss: jasp.QmlBool = Field(
        default=False, alias="tableClusterInformationBetweenSumOfSquares"
    )
    table_cluster_information_total_ss: jasp.QmlBool = Field(
        default=False, alias="tableClusterInformationTotalSumOfSquares"
    )
    validation_measures: jasp.QmlBool = False
    table_cluster_means: jasp.QmlBool = False

    # Common clustering plots
    elbow_method_plot: jasp.QmlBool = False
    tsne_cluster_plot: jasp.QmlBool = False
    tsne_cluster_plot_labels: jasp.QmlBool = False
    tsne_cluster_plot_legend: jasp.QmlBool = False
    matrix_plot: jasp.QmlBool = False
    add_ellips: jasp.QmlBool = False
    cluster_mean_plot: jasp.QmlBool = False
    cluster_mean_plot_bar_plot: jasp.QmlBool = False
    cluster_mean_plot_single_figure: jasp.QmlBool = False
    cluster_density_plot: jasp.QmlBool = False
    cluster_density_plot_single_figure: jasp.QmlBool = False


# ---------------------------------------------------------------------------
# Data preparation & splitting
# ---------------------------------------------------------------------------


def _is_categorical_series(data: jasp.Dataset, col_token: str, series: pl.Series) -> bool:
    """Detect whether a column is categorical (nominal/ordinal/string/enum)."""
    try:
        meta = data.column_meta(col_token)
        ctype = str(meta.get("column_type") or meta.get("type") or "").lower()
        if ctype in ("nominal", "ordinal", "string", "categorical"):
            return True
        if ctype == "scale":
            return False
    except Exception:
        pass
    dt = series.dtype
    if isinstance(dt, (pl.Categorical, pl.Enum)) or dt in (pl.Utf8, pl.String, pl.Boolean):
        return True
    return False


def _series_factor_levels(series: pl.Series) -> list[str]:
    """Preserve exact JASP factor level ordering consistently with `jasp.series_to_factor_labels`."""
    try:
        if isinstance(series.dtype, pl.Enum):
            lvls = jasp.factor_levels(series)
        elif series.dtype.is_float():
            clean = series.drop_nulls().drop_nans().unique().sort().to_list()
            lvls = [jasp.format_level_value(v) for v in clean]
        elif series.dtype == pl.Boolean:
            clean = series.drop_nulls().unique().sort().to_list()
            lvls = [jasp.format_level_value(v) for v in clean]
        else:
            lvls = jasp.factor_levels(series)
        if lvls:
            return [str(x) for x in lvls]
    except Exception:
        pass
    seen: list[str] = []
    for s in jasp.series_to_factor_labels(series):
        if s is not None and s not in seen:
            seen.append(s)
    return seen


@dataclass
class PreparedSupervisedData:
    """Complete-case preprocessed supervised split ready for model fitting."""

    task: Literal["regression", "classification"]
    target_token: str
    target_name: str
    predictor_tokens: list[str]
    predictor_names: list[str]
    n_total_rows: int
    n_complete: int
    complete_base_row_ids: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_val_idx: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    X_train_val: np.ndarray
    X_all: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    y_train_val: np.ndarray
    y_all: np.ndarray
    weights_train: np.ndarray | None
    weights_train_val: np.ndarray | None
    weights_all: np.ndarray | None
    class_levels: list[str]
    feature_schema: dict[str, Any]
    raw_df_all: pl.DataFrame  # decoded display column names, complete cases only
    test_indicator_all: np.ndarray  # 0 for train/val, 1 for test (aligned to complete cases)
    split_labels_all: list[str]  # "Training" / "Validation" / "Test"
    uses_validation_split: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def n_train(self) -> int:
        return int(self.train_idx.size)

    @property
    def n_val(self) -> int:
        return int(self.val_idx.size)

    @property
    def n_test(self) -> int:
        return int(self.test_idx.size)

    @property
    def n_train_val(self) -> int:
        return int(self.train_val_idx.size)

    @property
    def test_base_row_ids(self) -> list[int]:
        return [int(self.complete_base_row_ids[i]) for i in self.test_idx]

    @property
    def raw_train_df(self) -> pl.DataFrame:
        return self.raw_df_all[self.train_idx.tolist()]

    @property
    def raw_test_df(self) -> pl.DataFrame:
        return self.raw_df_all[self.test_idx.tolist()]

    @property
    def raw_train_val_df(self) -> pl.DataFrame:
        return self.raw_df_all[self.train_val_idx.tolist()]


def prepare_supervised_data(
    data: jasp.Dataset,
    opts: SupervisedBaseOptions,
    *,
    task: Literal["regression", "classification"],
    weight_col: str = "",
    uses_validation_split: bool = False,
    drop_first: bool = False,
    numeric_predictors_only: bool = False,
) -> PreparedSupervisedData:
    """Project, clean, encode, scale, and split supervised data cleanly."""
    target_tok = opts.target
    pred_toks = [c for c in opts.predictors if c and c != target_tok]
    if not target_tok or not pred_toks:
        raise ValueError("Please specify a target variable and at least one feature.")

    needed: list[str] = [target_tok] + pred_toks
    weight_tok = weight_col if (weight_col and weight_col in data.columns) else ""
    if weight_tok and weight_tok not in needed:
        needed.append(weight_tok)

    use_ind = (
        opts.holdout_data == "testSetIndicator"
        and bool(opts.test_set_indicator_variable)
        and opts.test_set_indicator_variable in data.columns
    )
    ind_tok = opts.test_set_indicator_variable if use_ind else ""
    if ind_tok and ind_tok not in needed:
        needed.append(ind_tok)

    sub = data.select(needed)
    df = sub.to_polars()
    n_total = df.height
    raw_rids = sub.base_row_ids()
    base_rids = (
        np.arange(n_total, dtype=np.int64)
        if raw_rids is None
        else np.asarray(raw_rids, dtype=np.int64)
    )

    target_disp = data.display_name(target_tok)
    pred_disps = [data.display_name(c) for c in pred_toks]

    # Ensure unique decoded predictor names (edge case if duplicate display names)
    seen_disp: dict[str, int] = {}
    unique_pred_disps: list[str] = []
    for d in pred_disps:
        cnt = seen_disp.get(d, 0)
        seen_disp[d] = cnt + 1
        unique_pred_disps.append(d if cnt == 0 else f"{d}_{cnt + 1}")
    pred_disps = unique_pred_disps

    # Complete-case mask
    mask = np.ones(n_total, dtype=bool)

    target_series = df.get_column(target_tok)
    class_levels: list[str] = []
    y_num_all: np.ndarray | None = None
    y_labels_all: list[str | None] | None = None
    if task == "regression":
        y_num_all = jasp.series_to_numeric(target_series).fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)
        mask &= np.isfinite(y_num_all)
    else:
        class_levels = _series_factor_levels(target_series)
        y_labels_all = jasp.series_to_factor_labels(target_series)
        mask &= np.array([v is not None and v != "" for v in y_labels_all], dtype=bool)

    cat_flags: list[bool] = []
    factor_levels_map: dict[str, list[str]] = {}
    raw_cols_dict: dict[str, list[Any]] = {}

    for tok, disp in zip(pred_toks, pred_disps):
        ser = df.get_column(tok)
        is_cat = False if numeric_predictors_only else _is_categorical_series(data, tok, ser)
        if is_cat:
            cat_flags.append(True)
            factor_levels_map[disp] = _series_factor_levels(ser)
            vals = jasp.series_to_factor_labels(ser)
            mask &= np.array([v is not None and v != "" for v in vals], dtype=bool)
            raw_cols_dict[disp] = ["" if v is None else v for v in vals]
        else:
            cat_flags.append(False)
            vals_f = jasp.series_to_numeric(ser).fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)
            mask &= np.isfinite(vals_f)
            raw_cols_dict[disp] = vals_f.tolist()

    weights_full: np.ndarray | None = None
    if weight_tok:
        w_arr = jasp.series_to_numeric(df.get_column(weight_tok)).fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)
        mask &= np.isfinite(w_arr) & (w_arr > 0)
        weights_full = w_arr

    ind_full: np.ndarray | None = None
    if ind_tok:
        ind_arr = jasp.series_to_numeric(df.get_column(ind_tok)).fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)
        mask &= np.isfinite(ind_arr)
        ind_full = ind_arr

    keep_indices = np.flatnonzero(mask)
    n_comp = int(keep_indices.size)
    if n_comp < 6:
        raise ValueError(
            f"Not enough complete observations ({n_comp}) after listwise missing-value exclusion (need at least 6)."
        )

    complete_rids = base_rids[keep_indices]
    raw_df_all = pl.DataFrame({k: [v[i] for i in keep_indices] for k, v in raw_cols_dict.items()})

    if task == "regression":
        assert y_num_all is not None
        y_all = y_num_all[keep_indices].astype(np.float64)
    else:
        assert y_labels_all is not None
        y_str = [str(y_labels_all[int(i)]) for i in keep_indices]
        # Keep only levels present in complete cases while preserving original factor order
        present_set = set(y_str)
        class_levels = [lv for lv in class_levels if lv in present_set]
        if len(class_levels) < 2:
            raise ValueError("Target variable must have at least 2 classes with complete observations.")
        lvl_map = {lv: idx for idx, lv in enumerate(class_levels)}
        y_all = np.array([lvl_map[s] for s in y_str], dtype=np.int64)

    weights_all = weights_full[keep_indices].astype(np.float64) if weights_full is not None else None

    # Train / Validation / Test split
    seed_val = effective_seed(opts.set_seed, opts.seed)
    rng = np.random.default_rng(seed_val)
    all_idx = np.arange(n_comp, dtype=np.int64)
    warnings: list[str] = []

    if ind_full is not None:
        ind_comp = ind_full[keep_indices]
        test_mask = ind_comp == 1
        train_val_mask = ~test_mask
        if int(np.sum(test_mask)) == 0 or int(np.sum(train_val_mask)) < 3:
            raise ValueError(
                "Test set indicator must contain both 0 (training) and 1 (test) values with at least 3 training cases."
            )
        test_idx = all_idx[test_mask]
        train_val_idx = all_idx[train_val_mask]
    else:
        test_frac = opts.test_fraction()
        n_test = max(1, min(n_comp - 3, int(round(n_comp * test_frac))))
        strat = y_all if _can_stratify(task, y_all, n_test, n_comp - n_test) else None
        train_val_idx, test_idx = train_test_split(
            all_idx,
            test_size=n_test,
            random_state=int(rng.integers(0, 2**31 - 1)),
            stratify=strat,
        )
        train_val_idx = np.sort(train_val_idx)
        test_idx = np.sort(test_idx)

    # Validation split if requested (manual percentage split during optimization)
    if uses_validation_split and opts.model_valid == "validationManual":
        val_frac = opts.validation_fraction()
        n_tv = int(train_val_idx.size)
        n_val = max(1, min(n_tv - 2, int(round(n_tv * val_frac))))
        y_tv = y_all[train_val_idx]
        strat_v = y_tv if _can_stratify(task, y_tv, n_val, n_tv - n_val) else None
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=n_val,
            random_state=int(rng.integers(0, 2**31 - 1)),
            stratify=strat_v,
        )
        train_idx = np.sort(train_idx)
        val_idx = np.sort(val_idx)
    else:
        train_idx = train_val_idx.copy()
        val_idx = np.array([], dtype=np.int64)

    # Guard: ensure classification training set contains at least 2 classes
    if task == "classification" and np.unique(y_all[train_idx]).size < 2:
        warnings.append("Training split had fewer than 2 classes; using stratified fallback split.")
        n_test = max(len(class_levels), min(n_comp - len(class_levels), int(round(n_comp * 0.2))))
        train_val_idx, test_idx = _safe_class_split(all_idx, y_all, n_test, seed_val)
        train_idx = train_val_idx.copy()
        val_idx = np.array([], dtype=np.int64)

    # Fit feature schema on training rows ONLY (prevents test leakage)
    raw_train_df = raw_df_all[train_idx.tolist()]
    feature_schema = fit_feature_schema(
        raw_train_df,
        pred_disps,
        categorical_flags=cat_flags,
        factor_levels_map=factor_levels_map,
        scale_variables=opts.scale_variables,
        drop_first=drop_first,
    )

    X_all = transform_raw_dataframe(raw_df_all, feature_schema)
    X_train = X_all[train_idx]
    X_val = X_all[val_idx] if val_idx.size > 0 else np.zeros((0, X_all.shape[1]), dtype=np.float64)
    X_test = X_all[test_idx]
    X_train_val = X_all[train_val_idx]

    test_indicator_all = np.zeros(n_comp, dtype=np.int64)
    test_indicator_all[test_idx] = 1
    split_labels = ["Training"] * n_comp
    for i in val_idx:
        split_labels[int(i)] = "Validation"
    for i in test_idx:
        split_labels[int(i)] = "Test"

    return PreparedSupervisedData(
        task=task,
        target_token=target_tok,
        target_name=target_disp,
        predictor_tokens=pred_toks,
        predictor_names=pred_disps,
        n_total_rows=n_total,
        n_complete=n_comp,
        complete_base_row_ids=complete_rids,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_val_idx=train_val_idx,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        X_train_val=X_train_val,
        X_all=X_all,
        y_train=y_all[train_idx],
        y_val=y_all[val_idx] if val_idx.size > 0 else np.array([], dtype=y_all.dtype),
        y_test=y_all[test_idx],
        y_train_val=y_all[train_val_idx],
        y_all=y_all,
        weights_train=weights_all[train_idx] if weights_all is not None else None,
        weights_train_val=weights_all[train_val_idx] if weights_all is not None else None,
        weights_all=weights_all,
        class_levels=class_levels,
        feature_schema=feature_schema,
        raw_df_all=raw_df_all,
        test_indicator_all=test_indicator_all,
        split_labels_all=split_labels,
        uses_validation_split=uses_validation_split and val_idx.size > 0,
        warnings=warnings,
    )


def _can_stratify(task: str, y: np.ndarray, n_test: int, n_train: int) -> bool:
    if task != "classification":
        return False
    vals, counts = np.unique(y, return_counts=True)
    if vals.size < 2:
        return False
    if int(np.min(counts)) < 2:
        return False
    return n_test >= vals.size and n_train >= vals.size


def _safe_class_split(
    all_idx: np.ndarray,
    y: np.ndarray,
    n_test: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_list: list[int] = []
    test_list: list[int] = []
    for cls in np.unique(y):
        cls_idx = all_idx[y == cls].copy()
        rng.shuffle(cls_idx)
        n_c_test = max(0, min(cls_idx.size - 1, int(round(cls_idx.size * (n_test / max(1, all_idx.size))))))
        test_list.extend(cls_idx[:n_c_test].tolist())
        train_list.extend(cls_idx[n_c_test:].tolist())
    if not test_list and len(train_list) > 2:
        test_list.append(train_list.pop())
    return np.sort(np.asarray(train_list, dtype=np.int64)), np.sort(np.asarray(test_list, dtype=np.int64))


def make_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    *,
    task: Literal["regression", "classification"],
    model_valid: str,
    no_of_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic CV `(train_idx, val_idx)` splits for K-Fold or LOO validation."""
    n = X.shape[0]
    if model_valid == "validationLeaveOneOut" and n <= 200:
        return list(LeaveOneOut().split(X))
    k = max(2, min(int(no_of_folds), n))
    if task == "classification":
        _, counts = np.unique(y, return_counts=True)
        min_c = int(np.min(counts)) if counts.size > 0 else 0
        if min_c >= 2:
            k_eff = min(k, min_c)
            return list(StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=seed).split(X, y))
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(X))


@dataclass
class PreparedClusteringData:
    """Complete-case preprocessed clustering matrix."""

    predictor_tokens: list[str]
    predictor_names: list[str]
    n_total_rows: int
    n_complete: int
    complete_base_row_ids: np.ndarray
    X: np.ndarray  # scaled if scaleVariables=True else raw
    X_raw: np.ndarray  # always unscaled original feature values
    scaled: bool


def prepare_clustering_data(
    data: jasp.Dataset,
    opts: ClusteringBaseOptions,
) -> PreparedClusteringData:
    """Project, clean, and optionally Z-score scale numeric clustering features."""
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
        arr = jasp.series_to_numeric(df.get_column(tok)).fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)
        mask &= np.isfinite(arr)
        cols.append(arr)

    keep = np.flatnonzero(mask)
    if keep.size < 3:
        raise ValueError(
            f"Not enough complete observations ({keep.size}) after removing missing values (need at least 3)."
        )

    X_raw = np.column_stack([c[keep] for c in cols]).astype(np.float64)
    if opts.scale_variables:
        X = np.empty_like(X_raw)
        for j in range(X_raw.shape[1]):
            mu_j, sd_j = safe_mean_and_std(X_raw[:, j], ddof=1)
            if not math.isfinite(sd_j) or sd_j <= 1e-12:
                sd_j = 1.0
            X[:, j] = (X_raw[:, j] - mu_j) / sd_j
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


# ---------------------------------------------------------------------------
# Metrics, Permutation Importance & Additive Explanations
# ---------------------------------------------------------------------------


def compute_regression_metrics(obs: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    """Exact Classic `jaspMachineLearning` regression evaluation metrics."""
    obs = np.asarray(obs, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid]
    pred = pred[valid]
    if obs.size == 0:
        return {
            "mse": None,
            "mse_scaled": None,
            "rmse": None,
            "mae": None,
            "mape": None,
            "r_squared": None,
        }

    mse = float(np.mean((obs - pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(obs - pred)))

    # Scaled MSE (ddof=1 matching R's sd())
    obs_mu, obs_sd = safe_mean_and_std(obs, ddof=1)
    pred_mu, pred_sd = safe_mean_and_std(pred, ddof=1)
    if math.isfinite(obs_sd) and obs_sd > 0 and math.isfinite(pred_sd) and pred_sd > 0:
        obs_s = (obs - obs_mu) / obs_sd
        pred_s = (pred - pred_mu) / pred_sd
        mse_scaled: float | None = float(np.mean((obs_s - pred_s) ** 2))
        r_val = safe_corrcoef_pair(obs, pred)
        r_squared: float | None = float(r_val**2) if math.isfinite(r_val) else None
    else:
        mse_scaled = None
        r_squared = None

    nonzero = np.abs(obs) > 1e-12
    mape: float | None = (
        float(np.mean(np.abs((obs[nonzero] - pred[nonzero]) / obs[nonzero])))
        if np.any(nonzero)
        else None
    )

    return {
        "mse": mse,
        "mse_scaled": mse_scaled,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r_squared": r_squared,
    }


def compute_classification_metrics(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    y_proba: np.ndarray,
    class_levels: list[str],
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, tuple[np.ndarray, np.ndarray, float]]]:
    """Exact Classic `jaspMachineLearning` per-class & average classification metrics + ROC curves."""
    k = len(class_levels)
    y_true_idx = np.asarray(y_true_idx, dtype=np.int64).ravel()
    y_pred_idx = np.asarray(y_pred_idx, dtype=np.int64).ravel()
    n = int(y_true_idx.size)

    # Confusion matrix: rows = observed, cols = predicted
    conf = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true_idx, y_pred_idx):
        if 0 <= t < k and 0 <= p < k:
            conf[int(t), int(p)] += 1

    # One-vs-rest ROC curves & AUCs
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    aucs: list[float | None] = []
    for c_idx, cname in enumerate(class_levels):
        y_bin = (y_true_idx == c_idx).astype(np.int64)
        scores = y_proba[:, c_idx] if (y_proba.ndim == 2 and c_idx < y_proba.shape[1]) else np.zeros(n)
        if np.unique(y_bin).size == 2:
            fpr_arr, tpr_arr, _ = roc_curve(y_bin, scores)
            auc_val = float(roc_auc_score(y_bin, scores))
            roc_data[cname] = (fpr_arr, tpr_arr, auc_val)
            aucs.append(auc_val)
        else:
            aucs.append(None)

    def _safe_div(num: float, den: float) -> float | None:
        return float(num / den) if den > 0 else None

    rows: list[dict[str, Any]] = []
    supports: list[int] = []
    metric_keys = [
        "accuracy",
        "precision",
        "recall",
        "fpr",
        "fdr",
        "f1",
        "mcc",
        "auc",
        "npv",
        "tnr",
        "fnr",
        "for_rate",
        "ts",
        "stp",
    ]
    per_class_vals: dict[str, list[float | None]] = {m: [] for m in metric_keys}

    for c_idx, cname in enumerate(class_levels):
        tp = int(np.sum((y_pred_idx == c_idx) & (y_true_idx == c_idx)))
        tn = int(np.sum((y_pred_idx != c_idx) & (y_true_idx != c_idx)))
        fn = int(np.sum((y_pred_idx != c_idx) & (y_true_idx == c_idx)))
        fp = int(np.sum((y_pred_idx == c_idx) & (y_true_idx != c_idx)))
        supp = tp + fn
        supports.append(supp)

        acc = _safe_div(tp + tn, tp + tn + fp + fn)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = (
            _safe_div(2.0 * prec * rec, prec + rec)
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else None
        )
        mcc_den = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = float((tp * tn - fp * fn) / np.sqrt(mcc_den)) if mcc_den > 0 else None
        tnr = _safe_div(tn, tn + fp)
        npv = _safe_div(tn, tn + fn)
        fnr = _safe_div(fn, fn + tp)
        fpr = _safe_div(fp, fp + tn)
        fdr = _safe_div(fp, fp + tp)
        for_rate = _safe_div(fn, fn + tn)
        ts = _safe_div(tp, tp + fn + fp)
        stp = _safe_div(tp + fp, tp + fn + fp + tn)
        auc_v = aucs[c_idx]

        row = {
            "group": cname,
            "support": supp,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "fpr": fpr,
            "fdr": fdr,
            "f1": f1,
            "mcc": mcc,
            "auc": auc_v,
            "npv": npv,
            "tnr": tnr,
            "fnr": fnr,
            "for_rate": for_rate,
            "ts": ts,
            "stp": stp,
        }
        rows.append(row)
        for m in metric_keys:
            per_class_vals[m].append(row[m])

    # Average / Total row (exact Classic R weighting: precision/recall/f1 weighted by support, stp summed, others mean)
    total_supp = int(sum(supports))

    def _mean_nonnull(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(clean)) if clean else None

    def _weighted_mean(vals: list[float | None]) -> float | None:
        num = 0.0
        den = 0.0
        for v, s in zip(vals, supports):
            if v is not None and np.isfinite(v):
                num += v * s
                den += s
        return float(num / den) if den > 0 else None

    avg_row = {
        "group": "Average / Total",
        "support": total_supp,
        "accuracy": _mean_nonnull(per_class_vals["accuracy"]),
        "precision": _weighted_mean(per_class_vals["precision"]),
        "recall": _weighted_mean(per_class_vals["recall"]),
        "fpr": _mean_nonnull(per_class_vals["fpr"]),
        "fdr": _mean_nonnull(per_class_vals["fdr"]),
        "f1": _weighted_mean(per_class_vals["f1"]),
        "mcc": _mean_nonnull(per_class_vals["mcc"]),
        "auc": _mean_nonnull(per_class_vals["auc"]),
        "npv": _mean_nonnull(per_class_vals["npv"]),
        "tnr": _mean_nonnull(per_class_vals["tnr"]),
        "fnr": _mean_nonnull(per_class_vals["fnr"]),
        "for_rate": _mean_nonnull(per_class_vals["for_rate"]),
        "ts": _mean_nonnull(per_class_vals["ts"]),
        "stp": float(sum(v for v in per_class_vals["stp"] if v is not None)) if any(v is not None for v in per_class_vals["stp"]) else None,
    }
    rows.append(avg_row)
    return rows, conf, roc_data


def compute_permutation_importance(
    estimator: Any,
    raw_test_df: pl.DataFrame,
    y_test: np.ndarray,
    feature_schema: dict[str, Any],
    *,
    task: Literal["regression", "classification"],
    class_levels: list[str],
    n_permutations: int = 50,
    seed: int = 1,
) -> tuple[list[dict[str, Any]], str]:
    """Compute DALEX-style mean dropout loss over `n_permutations` permutations."""
    raw_names: list[str] = feature_schema["raw_names"]
    n = raw_test_df.height
    B = max(1, min(int(n_permutations), 200))
    rng = np.random.default_rng(seed)

    if task == "regression":
        loss_label = "root mean squared error (RMSE)"
    elif len(class_levels) == 2:
        loss_label = "1 - area under curve (AUC)"
    else:
        loss_label = "cross entropy"

    def _eval_loss(df_eval: pl.DataFrame) -> float:
        X_e = transform_raw_dataframe(df_eval, feature_schema)
        hard, probs = predict_from_estimator(estimator, X_e, task=task, class_levels=class_levels)
        if task == "regression":
            return float(np.sqrt(np.mean((y_test - hard) ** 2)))
        assert probs is not None
        if len(class_levels) == 2:
            y_bin = (y_test == 1).astype(np.int64)
            if np.unique(y_bin).size == 2:
                return float(1.0 - roc_auc_score(y_bin, probs[:, 1]))
            return float(np.mean(hard != np.array([class_levels[int(i)] for i in y_test], dtype=object)))
        p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
        p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
        return float(log_loss(y_test, p_clip, labels=list(range(len(class_levels)))))

    results: list[dict[str, Any]] = []
    for f_idx, fname in enumerate(raw_names):
        jasp.check_cancelled()
        losses = np.empty(B, dtype=np.float64)
        col_vals = raw_test_df.get_column(fname).to_list()
        for b in range(B):
            if b % 10 == 0:
                jasp.check_cancelled()
            perm = rng.permutation(n)
            perm_vals = [col_vals[int(i)] for i in perm]
            df_perm = raw_test_df.with_columns(pl.Series(name=fname, values=perm_vals))
            losses[b] = _eval_loss(df_perm)
        results.append(
            {
                "predictor": fname,
                "dl": safe_mean(losses),
                "se": float(safe_std(losses, ddof=1) / math.sqrt(B)) if B > 1 else 0.0,
            }
        )
    results.sort(key=lambda r: -(r["dl"] if np.isfinite(r["dl"]) else -1e9))
    return results, loss_label


def compute_additive_explanations(
    estimator: Any,
    background_df: pl.DataFrame,
    target_df: pl.DataFrame,
    feature_schema: dict[str, Any],
    *,
    task: Literal["regression", "classification"],
    class_levels: list[str],
    from_index: int = 1,
    to_index: int = 5,
) -> list[dict[str, Any]]:
    """Fast exact additive break-down explanations (`Base + sum(contrib_j) == Predicted`)."""
    raw_names: list[str] = feature_schema["raw_names"]
    n_target = target_df.height
    if n_target == 0 or background_df.height == 0:
        return []

    start = max(1, min(int(from_index), n_target))
    end = max(start, min(int(to_index), n_target))
    # Cap displayed rows per run to avoid massive tables
    end = min(end, start + 49)

    X_bg = transform_raw_dataframe(background_df, feature_schema)
    bg_hard, bg_probs = predict_from_estimator(estimator, X_bg, task=task, class_levels=class_levels)
    X_sub = transform_raw_dataframe(target_df[start - 1 : end], feature_schema)
    sub_hard, sub_probs = predict_from_estimator(estimator, X_sub, task=task, class_levels=class_levels)

    out_rows: list[dict[str, Any]] = []
    for rel_i, case_1idx in enumerate(range(start, end + 1)):
        jasp.check_cancelled()
        obs_row = target_df.row(case_1idx - 1, named=True)

        if task == "regression":
            base_val = float(np.mean(bg_hard))
            pred_val: Any = float(sub_hard[rel_i])
            cls_idx = -1

            def _score_df(df_curr: pl.DataFrame) -> float:
                h, _ = predict_from_estimator(
                    estimator,
                    transform_raw_dataframe(df_curr, feature_schema),
                    task="regression",
                    class_levels=[],
                )
                return float(np.mean(h))
        else:
            assert bg_probs is not None and sub_probs is not None
            pred_cls = str(sub_hard[rel_i])
            cls_idx = class_levels.index(pred_cls) if pred_cls in class_levels else int(np.argmax(sub_probs[rel_i]))
            pred_prob = float(sub_probs[rel_i, cls_idx])
            base_val = float(np.mean(bg_probs[:, cls_idx]))
            pred_val = f"{class_levels[cls_idx]} ({pred_prob:.3f})"

            def _score_df(df_curr: pl.DataFrame, _c: int = cls_idx) -> float:
                _, pr = predict_from_estimator(
                    estimator,
                    transform_raw_dataframe(df_curr, feature_schema),
                    task="classification",
                    class_levels=class_levels,
                )
                assert pr is not None
                return float(np.mean(pr[:, _c]))

        # Rank features by single-feature marginal impact (break-down heuristic)
        marginal_impacts: list[tuple[float, str]] = []
        for fname in raw_names:
            val = obs_row[fname]
            df_one = background_df.with_columns(
                pl.Series(name=fname, values=[val] * background_df.height)
            )
            marginal_impacts.append((abs(_score_df(df_one) - base_val), fname))
        marginal_impacts.sort(key=lambda t: -t[0])

        # Sequential conditioning guarantees Base + sum(contribs) == Predicted exactly
        curr_df = background_df.clone()
        prev_val = base_val
        contribs: dict[str, float] = {}
        for _, fname in marginal_impacts:
            val = obs_row[fname]
            curr_df = curr_df.with_columns(
                pl.Series(name=fname, values=[val] * curr_df.height)
            )
            curr_val = _score_df(curr_df)
            contribs[fname] = float(curr_val - prev_val)
            prev_val = curr_val

        row_dict: dict[str, Any] = {
            "case": case_1idx,
            "predicted": pred_val,
            "base": base_val,
        }
        for j, fname in enumerate(raw_names):
            row_dict[f"f_{j}"] = contribs[fname]
        out_rows.append(row_dict)

    return out_rows


# ---------------------------------------------------------------------------
# Shared Report Rendering Helpers (Tables, Plots, Exports)
# ---------------------------------------------------------------------------


def add_regression_common_outputs(
    report: jasp.Report,
    prep: PreparedSupervisedData,
    opts: RegressionBaseOptions,
    *,
    estimator: Any,
    method: str,
    test_pred: np.ndarray,
    all_pred: np.ndarray,
    hyperparameters: dict[str, Any] | None = None,
) -> None:
    """Emit all shared Regression tables, plots, columns, and trained-model dataset."""
    from ._plots import plot_data_split, plot_predicted_vs_observed

    metrics = compute_regression_metrics(prep.y_test, test_pred)

    if opts.validation_measures:
        rows = [
            {"metric": "MSE", "value": metrics["mse"]},
            {"metric": "MSE (scaled)", "value": metrics["mse_scaled"]},
            {"metric": "RMSE", "value": metrics["rmse"]},
            {"metric": "MAE / MAD", "value": metrics["mae"]},
            {"metric": "MAPE", "value": metrics["mape"]},
            {"metric": "R²", "value": metrics["r_squared"]},
        ]
        footnotes: list[jasp.Footnote] = []
        if metrics["r_squared"] is None:
            footnotes.append(
                jasp.Footnote(
                    id="r2_const",
                    text="R² cannot be computed due to lack of variance in the predictions.",
                )
            )
        report.table(
            "validation_measures",
            title="Evaluation Metrics",
            columns=[
                jasp.TableColumn(key="metric", label="Metric", type="string"),
                jasp.TableColumn(key="value", label="Value", type="number"),
            ],
            rows=rows,
            footnotes=footnotes,
        )

    if opts.feature_importance_table:
        fi_rows, loss_label = compute_permutation_importance(
            estimator,
            prep.raw_test_df,
            prep.y_test,
            prep.feature_schema,
            task="regression",
            class_levels=[],
            n_permutations=opts.feature_importance_permutations,
            seed=effective_seed(opts.set_seed, opts.seed),
        )
        report.table(
            "feature_importance",
            title="Feature Importance Metrics",
            columns=[
                jasp.TableColumn(key="predictor", label="Feature", type="string"),
                jasp.TableColumn(key="dl", label="Mean dropout loss", type="number"),
            ],
            rows=[{"predictor": r["predictor"], "dl": r["dl"]} for r in fi_rows],
            footnotes=[
                jasp.Footnote(
                    id="fi_perm",
                    text=f"Mean dropout loss (defined as {loss_label}) is based on {opts.feature_importance_permutations} permutations.",
                )
            ],
        )

    if opts.table_shap:
        bg_df = prep.raw_train_df
        if bg_df.height > 100:
            rng = np.random.default_rng(effective_seed(opts.set_seed, opts.seed))
            bg_df = bg_df[sorted(rng.choice(bg_df.height, size=100, replace=False).tolist())]
        shap_rows = compute_additive_explanations(
            estimator,
            bg_df,
            prep.raw_test_df,
            prep.feature_schema,
            task="regression",
            class_levels=[],
            from_index=opts.from_index,
            to_index=opts.to_index,
        )
        cols = [
            jasp.TableColumn(key="case", label="Case", type="int"),
            jasp.TableColumn(key="predicted", label="Predicted", type="number"),
            jasp.TableColumn(key="base", label="Base", type="number"),
        ] + [
            jasp.TableColumn(key=f"f_{j}", label=fname, type="number")
            for j, fname in enumerate(prep.predictor_names)
        ]
        report.table(
            "explain_predictions",
            title="Additive Explanations for Predictions of Test Set Cases",
            columns=cols,
            rows=shap_rows,
            footnotes=[
                jasp.Footnote(
                    id="shap_reg",
                    text="Displayed values represent feature contributions to the predicted value relative to the mean prediction without features (column 'Base') for the test set.",
                )
            ],
        )

    if opts.data_split_plot:
        report.plot(
            "data_split",
            "Data Split",
            plot_data_split(prep.n_train, prep.n_val, prep.n_test),
        )

    if opts.predicted_performance_plot:
        report.plot(
            "predictive_performance",
            "Predictive Performance Plot",
            plot_predicted_vs_observed(
                prep.y_test,
                test_pred,
                row_ids=prep.test_base_row_ids,
                target_name=prep.target_name,
            ),
        )

    # Exports: predictions column, test indicator column, saved trained model dataset
    emit_supervised_exports(
        report,
        prep,
        opts,
        estimator=estimator,
        method=method,
        all_hard=all_pred,
        all_probs=None,
        hyperparameters=hyperparameters or {},
    )


def add_classification_common_outputs(
    report: jasp.Report,
    prep: PreparedSupervisedData,
    opts: ClassificationBaseOptions,
    *,
    estimator: Any,
    method: str,
    test_pred_idx: np.ndarray,
    test_proba: np.ndarray,
    all_pred_idx: np.ndarray,
    all_proba: np.ndarray,
    hyperparameters: dict[str, Any] | None = None,
    decision_fit_fn: Callable[[np.ndarray, np.ndarray], Any] | None = None,
) -> None:
    """Emit all shared Classification tables, plots, columns, and trained-model dataset."""
    from ._plots import (
        plot_andrews_curves,
        plot_data_split,
        plot_decision_boundary_matrix,
        plot_roc_curves,
    )

    metrics_rows, conf, roc_data = compute_classification_metrics(
        prep.y_test, test_pred_idx, test_proba, prep.class_levels
    )

    if opts.confusion_table:
        _add_confusion_table(
            report,
            conf,
            prep.class_levels,
            n_test=prep.n_test,
            proportions=opts.confusion_proportions,
            transpose=opts.confusion_transpose,
        )

    if opts.class_proportions_table:
        _add_class_proportions_table(report, prep)

    if opts.validation_measures:
        report.table(
            "validation_measures",
            title="Evaluation Metrics",
            columns=[
                jasp.TableColumn(key="group", label="", type="string"),
                jasp.TableColumn(key="support", label="Support", type="int"),
                jasp.TableColumn(key="accuracy", label="Accuracy", type="number"),
                jasp.TableColumn(key="precision", label="Precision (PPV)", type="number"),
                jasp.TableColumn(key="recall", label="Recall (TPR)", type="number"),
                jasp.TableColumn(key="f1", label="F1 Score", type="number"),
                jasp.TableColumn(key="mcc", label="MCC", type="number"),
                jasp.TableColumn(key="auc", label="AUC", type="number"),
                jasp.TableColumn(key="fpr", label="FPR", type="number"),
                jasp.TableColumn(key="fdr", label="FDR", type="number"),
                jasp.TableColumn(key="npv", label="NPV", type="number"),
                jasp.TableColumn(key="tnr", label="TNR", type="number"),
                jasp.TableColumn(key="fnr", label="FNR", type="number"),
                jasp.TableColumn(key="for_rate", label="FOR", type="number"),
                jasp.TableColumn(key="ts", label="Threat Score", type="number"),
                jasp.TableColumn(key="stp", label="Statistical Parity", type="number"),
            ],
            rows=metrics_rows,
            footnotes=[
                jasp.Footnote(
                    id="cls_ovr",
                    text="All metrics are calculated for every class against all other classes.",
                )
            ],
        )

    if opts.feature_importance_table:
        fi_rows, loss_label = compute_permutation_importance(
            estimator,
            prep.raw_test_df,
            prep.y_test,
            prep.feature_schema,
            task="classification",
            class_levels=prep.class_levels,
            n_permutations=opts.feature_importance_permutations,
            seed=effective_seed(opts.set_seed, opts.seed),
        )
        report.table(
            "feature_importance",
            title="Feature Importance Metrics",
            columns=[
                jasp.TableColumn(key="predictor", label="Feature", type="string"),
                jasp.TableColumn(key="dl", label="Mean dropout loss", type="number"),
            ],
            rows=[{"predictor": r["predictor"], "dl": r["dl"]} for r in fi_rows],
            footnotes=[
                jasp.Footnote(
                    id="fi_perm",
                    text=f"Mean dropout loss (defined as {loss_label}) is based on {opts.feature_importance_permutations} permutations.",
                )
            ],
        )

    if opts.table_shap:
        bg_df = prep.raw_train_df
        if bg_df.height > 100:
            rng = np.random.default_rng(effective_seed(opts.set_seed, opts.seed))
            bg_df = bg_df[sorted(rng.choice(bg_df.height, size=100, replace=False).tolist())]
        shap_rows = compute_additive_explanations(
            estimator,
            bg_df,
            prep.raw_test_df,
            prep.feature_schema,
            task="classification",
            class_levels=prep.class_levels,
            from_index=opts.from_index,
            to_index=opts.to_index,
        )
        cols = [
            jasp.TableColumn(key="case", label="Case", type="int"),
            jasp.TableColumn(key="predicted", label="Predicted", type="string"),
            jasp.TableColumn(key="base", label="Base", type="number"),
        ] + [
            jasp.TableColumn(key=f"f_{j}", label=fname, type="number")
            for j, fname in enumerate(prep.predictor_names)
        ]
        report.table(
            "explain_predictions",
            title="Additive Explanations for Predictions of Test Set Cases",
            columns=cols,
            rows=shap_rows,
            footnotes=[
                jasp.Footnote(
                    id="shap_cls",
                    text="Displayed values represent feature contributions to the predicted class probability relative to the base probability without features (column 'Base') for the test set.",
                )
            ],
        )

    if opts.data_split_plot:
        report.plot(
            "data_split",
            "Data Split",
            plot_data_split(prep.n_train, prep.n_val, prep.n_test),
        )

    if opts.roc_curve and roc_data:
        report.plot(
            "roc_curve",
            "ROC Curves Plot",
            plot_roc_curves(roc_data, target_name=prep.target_name),
        )

    if opts.andrews_curve:
        if prep.X_all.shape[1] < 2:
            report.callout(
                "andrews_info",
                "Andrews curves require a minimum of 2 feature variables.",
                level="info",
                title="Andrews Curves Plot",
            )
        else:
            y_all_labels = [prep.class_levels[int(i)] for i in prep.y_all]
            report.plot(
                "andrews_curve",
                "Andrews Curves Plot",
                plot_andrews_curves(
                    prep.X_all,
                    y_all_labels,
                    class_levels=prep.class_levels,
                    target_name=prep.target_name,
                    seed=effective_seed(opts.set_seed, opts.seed),
                ),
            )

    if opts.decision_boundary:
        num_indices = [
            i
            for i, is_cat in enumerate(prep.feature_schema["is_categorical"])
            if not is_cat
        ]
        if len(num_indices) >= 2:
            use_indices = num_indices[:4]
            col_groups = prep.feature_schema["feature_col_groups"]
            enc_cols = [col_groups[i][0] for i in use_indices]
            feat_names = [prep.predictor_names[i] for i in use_indices]
            chart = plot_decision_boundary_matrix(
                prep.X_train_val[:, enc_cols],
                prep.y_train_val,
                prep.X_all[:, enc_cols],
                prep.y_all,
                feature_names=feat_names,
                class_levels=prep.class_levels,
                target_name=prep.target_name,
                fit_2d_fn=decision_fit_fn,
                show_points=opts.points_shown,
                show_legend=opts.legend_shown,
                row_ids=prep.complete_base_row_ids.tolist(),
            )
            report.plot("decision_boundary", "Decision Boundary Matrix", chart)
        else:
            report.callout(
                "decision_boundary_info",
                "Cannot create decision boundary matrix: at least two numeric features are required.",
                level="info",
                title="Decision Boundary Matrix",
            )

    all_hard_str = np.array([prep.class_levels[int(i)] for i in all_pred_idx], dtype=object)
    emit_supervised_exports(
        report,
        prep,
        opts,
        estimator=estimator,
        method=method,
        all_hard=all_hard_str,
        all_probs=all_proba,
        hyperparameters=hyperparameters or {},
    )


def _add_confusion_table(
    report: jasp.Report,
    conf: np.ndarray,
    class_levels: list[str],
    *,
    n_test: int,
    proportions: bool,
    transpose: bool,
) -> None:
    mat = conf.T if transpose else conf
    row_header = "Predicted" if transpose else "Observed"
    col_overtitle = "Observed" if transpose else "Predicted"
    cols = [
        jasp.TableColumn(key="axis", label="", type="string"),
        jasp.TableColumn(key="level", label="", type="string"),
    ]
    for j, lv in enumerate(class_levels):
        cols.append(
            jasp.TableColumn(
                key=f"c_{j}",
                label=lv,
                type="number" if proportions else "int",
                overtitle=col_overtitle,
            )
        )
    rows: list[dict[str, Any]] = []
    for i, lv in enumerate(class_levels):
        r: dict[str, Any] = {"axis": row_header if i == 0 else "", "level": lv}
        for j in range(len(class_levels)):
            val = int(mat[i, j])
            r[f"c_{j}"] = round(val / max(1, n_test), 3) if proportions else val
        rows.append(r)
    report.table("confusion_matrix", title="Confusion Matrix", columns=cols, rows=rows)


def _add_class_proportions_table(report: jasp.Report, prep: PreparedSupervisedData) -> None:
    cols = [
        jasp.TableColumn(key="level", label="", type="string"),
        jasp.TableColumn(key="dataset", label="Data Set", type="number"),
    ]
    if prep.uses_validation_split:
        cols.append(jasp.TableColumn(key="train", label="Training Set", type="number"))
        cols.append(jasp.TableColumn(key="valid", label="Validation Set", type="number"))
    else:
        cols.append(
            jasp.TableColumn(
                key="train",
                label="Training Set" if prep.n_val == 0 else "Training and Validation Set",
                type="number",
            )
        )
    cols.append(jasp.TableColumn(key="test", label="Test Set", type="number"))

    rows: list[dict[str, Any]] = []
    for idx, lv in enumerate(prep.class_levels):
        r: dict[str, Any] = {
            "level": lv,
            "dataset": float(np.mean(prep.y_all == idx)) if prep.n_complete > 0 else 0.0,
            "train": float(np.mean(prep.y_train == idx)) if prep.n_train > 0 else 0.0,
            "test": float(np.mean(prep.y_test == idx)) if prep.n_test > 0 else 0.0,
        }
        if prep.uses_validation_split:
            r["valid"] = float(np.mean(prep.y_val == idx)) if prep.n_val > 0 else 0.0
        rows.append(r)
    report.table("class_proportions", title="Class Proportions", columns=cols, rows=rows)


def emit_supervised_exports(
    report: jasp.Report,
    prep: PreparedSupervisedData,
    opts: SupervisedBaseOptions,
    *,
    estimator: Any,
    method: str,
    all_hard: np.ndarray,
    all_probs: np.ndarray | None,
    hyperparameters: dict[str, Any],
) -> None:
    """Emit predicted values, class probabilities, test indicator column, and trained model dataset."""
    rids = prep.complete_base_row_ids.tolist()

    if opts.add_predictions and opts.predictions_column.strip():
        col_name = opts.predictions_column.strip()
        if prep.task == "regression":
            report.output_column(
                "predictions",
                name=col_name,
                values=[float(v) for v in all_hard],
                row_ids=rids,
                column_type="scale",
                description=f"Predicted {prep.target_name} from {method}.",
            )
        else:
            report.output_column(
                "predictions",
                name=col_name,
                values=[str(v) for v in all_hard],
                row_ids=rids,
                column_type="nominal",
                levels=prep.class_levels,
                description=f"Predicted {prep.target_name} class from {method}.",
            )
            if opts.add_probabilities and all_probs is not None:
                for c_idx, cname in enumerate(prep.class_levels):
                    report.output_column(
                        f"prob_{c_idx}",
                        name=f"{col_name}_{cname}",
                        values=[float(v) for v in all_probs[:, c_idx]],
                        row_ids=rids,
                        column_type="scale",
                        description=f"Predicted probability for class '{cname}' ({method}).",
                    )

    if opts.add_indicator and opts.test_indicator_column.strip():
        report.output_column(
            "test_indicator",
            name=opts.test_indicator_column.strip(),
            values=[int(v) for v in prep.test_indicator_all],
            row_ids=rids,
            column_type="scale",
            description="Generated holdout test set indicator (0 = training/validation, 1 = test).",
        )

    if opts.save_model:
        artifact = TrainedModelArtifact(
            task=prep.task,
            method=method,
            target_name=prep.target_name,
            n_train=prep.n_train_val,
            scaled=prep.feature_schema["scaled"],
            feature_schema=prep.feature_schema,
            estimator=estimator,
            class_levels=prep.class_levels,
            hyperparameters=hyperparameters,
            background_rows=sample_background_rows(
                prep.raw_train_val_df,
                prep.predictor_names,
                seed=effective_seed(opts.set_seed, opts.seed),
            ),
        )
        emit_trained_model_dataset(report, artifact, custom_title=opts.save_model_title)


# ---------------------------------------------------------------------------
# kknn-exact Weighted k-Nearest Neighbors (k+1 bandwidth normalization)
# ---------------------------------------------------------------------------


_KKNN_KERNELS = frozenset(
    {
        "rectangular",
        "triangular",
        "epanechnikov",
        "biweight",
        "triweight",
        "cos",
        "inv",
        "gaussian",
        "rank",
        "optimal",
    }
)


def compute_kknn_weights(
    d_k: np.ndarray,
    maxdist: np.ndarray,
    kernel: str = "rectangular",
    n_features: int = 1,
) -> np.ndarray:
    """Compute exact `kknn::kknn` kernel weights normalizing `d_k` by the `(k+1)`-th neighbor distance."""
    d_arr = np.asarray(d_k, dtype=np.float64)
    n_q, k = d_arr.shape
    if k == 0 or n_q == 0:
        return np.ones_like(d_arr)

    kern = str(kernel or "rectangular").lower()
    if kern not in _KKNN_KERNELS:
        kern = "rectangular"

    if kern == "rectangular":
        return np.ones((n_q, k), dtype=np.float64)

    if kern == "rank":
        ranks = stats.rankdata(d_arr, method="average", axis=1)
        return np.maximum((float(k) + 1.0) - ranks, 1e-12)

    if kern == "optimal":
        d_eff = max(1, int(n_features))
        r = np.arange(1, k + 1, dtype=np.float64)
        # Exact Samworth (2012) / kknn:::optKernel(k, d)
        opt_w = (1.0 / float(k)) * (
            1.0
            + d_eff / 2.0
            - (d_eff / (2.0 * (float(k) ** (2.0 / d_eff))))
            * (r ** (1.0 + 2.0 / d_eff) - (r - 1.0) ** (1.0 + 2.0 / d_eff))
        )
        opt_w = np.maximum(opt_w, 1e-12)
        order = np.argsort(d_arr, axis=1, kind="mergesort")
        w = np.empty((n_q, k), dtype=np.float64)
        row_idx = np.arange(n_q)[:, None]
        w[row_idx, order] = opt_w[None, :]
        return w

    md = np.maximum(np.asarray(maxdist, dtype=np.float64).reshape(n_q, 1), 1e-6)
    u = np.clip(d_arr / md, 1e-6, 1.0 - 1e-6)

    if kern == "inv":
        w = 1.0 / u
    elif kern == "triangular":
        w = 1.0 - u
    elif kern == "epanechnikov":
        w = 0.75 * (1.0 - u * u)
    elif kern == "biweight":
        w = (15.0 / 16.0) * (1.0 - u * u) ** 2
    elif kern == "triweight":
        w = (35.0 / 32.0) * (1.0 - u * u) ** 3
    elif kern == "cos":
        w = np.cos(u * (np.pi / 2.0))
    elif kern == "gaussian":
        alpha = 1.0 / (2.0 * (float(k) + 1.0))
        qua = abs(float(stats.norm.ppf(alpha)))
        w = stats.norm.pdf(u * qua)
    else:
        w = np.ones((n_q, k), dtype=np.float64)

    w = np.where(np.isfinite(w) & (w > 0.0), w, 1e-12)
    return w


class JaspWeightedKnnRegressor:
    """Picklable `kknn`-compatible kNN regressor using `(k+1)`-th neighbor bandwidth normalization."""

    def __init__(
        self,
        n_neighbors: int = 3,
        kernel: str = "rectangular",
        p: float = 2.0,
    ) -> None:
        self.n_neighbors = max(1, int(n_neighbors))
        kern = str(kernel or "rectangular").lower()
        self.kernel = kern if kern in _KKNN_KERNELS else "rectangular"
        self.p = max(1.0, float(p))
        self._nn: NearestNeighbors | None = None
        self._y_train: np.ndarray = np.zeros(0, dtype=np.float64)
        self._n_train: int = 0
        self._n_features: int = 1

    def fit(self, X: np.ndarray, y: np.ndarray) -> JaspWeightedKnnRegressor:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        self._n_train, self._n_features = X_arr.shape
        self._y_train = np.asarray(y, dtype=np.float64).ravel().copy()
        self._nn = NearestNeighbors(metric="minkowski", p=self.p).fit(X_arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._nn is not None
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)

        k = max(1, min(self.n_neighbors, self._n_train))
        k_query = min(k + 1, self._n_train)
        dists, indices = self._nn.kneighbors(X_arr, n_neighbors=k_query, return_distance=True)
        d_k = dists[:, :k]
        idx_k = indices[:, :k]
        if k_query > k:
            maxdist = dists[:, k : k + 1]
        else:
            maxdist = np.max(d_k, axis=1, keepdims=True) * 1.0001
        w = compute_kknn_weights(d_k, maxdist, self.kernel, n_features=self._n_features)
        y_nb = self._y_train[idx_k]
        w_sum = np.maximum(np.sum(w, axis=1), 1e-12)
        return np.sum(w * y_nb, axis=1) / w_sum


class JaspWeightedKnnClassifier:
    """Picklable `kknn`-compatible kNN classifier using `(k+1)`-th neighbor bandwidth normalization."""

    def __init__(
        self,
        n_neighbors: int = 3,
        kernel: str = "rectangular",
        p: float = 2.0,
    ) -> None:
        self.n_neighbors = max(1, int(n_neighbors))
        kern = str(kernel or "rectangular").lower()
        self.kernel = kern if kern in _KKNN_KERNELS else "rectangular"
        self.p = max(1.0, float(p))
        self._nn: NearestNeighbors | None = None
        self._y_train: np.ndarray = np.zeros(0, dtype=np.int64)
        self.classes_: np.ndarray = np.zeros(0, dtype=np.int64)
        self._n_train: int = 0
        self._n_features: int = 1

    def fit(self, X: np.ndarray, y: np.ndarray) -> JaspWeightedKnnClassifier:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        self._n_train, self._n_features = X_arr.shape
        self._y_train = np.asarray(y, dtype=np.int64).ravel().copy()
        self.classes_ = np.unique(self._y_train)
        self._nn = NearestNeighbors(metric="minkowski", p=self.p).fit(X_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._nn is not None
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        n_q = X_arr.shape[0]
        n_cls = self.classes_.size
        if n_q == 0:
            return np.zeros((0, n_cls), dtype=np.float64)

        k = max(1, min(self.n_neighbors, self._n_train))
        k_query = min(k + 1, self._n_train)
        dists, indices = self._nn.kneighbors(X_arr, n_neighbors=k_query, return_distance=True)
        d_k = dists[:, :k]
        idx_k = indices[:, :k]
        if k_query > k:
            maxdist = dists[:, k : k + 1]
        else:
            maxdist = np.max(d_k, axis=1, keepdims=True) * 1.0001
        w = compute_kknn_weights(d_k, maxdist, self.kernel, n_features=self._n_features)
        y_nb = self._y_train[idx_k]

        probs = np.zeros((n_q, n_cls), dtype=np.float64)
        for c_i, c_val in enumerate(self.classes_):
            probs[:, c_i] = np.sum(w * (y_nb == c_val), axis=1)
        row_sums = np.sum(probs, axis=1, keepdims=True)
        valid = row_sums.ravel() > 0.0
        if np.any(valid):
            probs[valid] /= row_sums[valid]
        if np.any(~valid) and n_cls > 0:
            probs[~valid] = 1.0 / float(n_cls)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if probs.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        return self.classes_[np.argmax(probs, axis=1)]
