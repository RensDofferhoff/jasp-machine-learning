"""Supervised Regression analyses (8) for NEO JASP Machine Learning (`jaspMachineLearningNeo`)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

import jasp

from ._common import (
    PreparedSupervisedData,
    RegressionBaseOptions,
    add_regression_common_outputs,
    coerce_ci_level,
    coerce_layers,
    coerce_percent_fraction,
    effective_seed,
    make_cv_splits,
    prepare_supervised_data,
)
from ._plots import (
    plot_bar_importance,
    plot_decision_tree,
    plot_line_curve,
    plot_neural_network,
)

# ---------------------------------------------------------------------------
# Shared numeric, formatting, and feature-aggregation helpers
# ---------------------------------------------------------------------------


def _safe_float(val: Any) -> float | None:
    """Convert numeric scalar to finite JSON-safe float, or `None` for NaN/Inf."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=np.float64).ravel() - np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(diff * diff)) if diff.size > 0 else 0.0


def _aggregate_encoded_importances(
    encoded_values: np.ndarray,
    raw_names: list[str],
    col_groups: list[list[int]],
    *,
    normalize_pct: bool = False,
) -> list[tuple[str, float]]:
    """Aggregate encoded (one-hot) feature importances back to raw predictor level."""
    vals = np.asarray(encoded_values, dtype=np.float64).ravel()
    agg: list[float] = []
    for grp in col_groups:
        s = float(sum(vals[i] for i in grp if 0 <= i < vals.size and np.isfinite(vals[i])))
        agg.append(max(0.0, s))
    if normalize_pct:
        total = float(sum(agg))
        if total > 0.0:
            agg = [100.0 * v / total for v in agg]
    return list(zip(raw_names, agg))


def _format_regression_equation(
    target_name: str,
    term_names: list[str],
    coefs: np.ndarray,
    intercept: float | None,
) -> str:
    """Format a readable regression equation string."""
    parts: list[str] = []
    if intercept is not None and np.isfinite(intercept):
        parts.append(f"{float(intercept):.3f}")
    for name, c in zip(term_names, coefs):
        if not np.isfinite(c):
            continue
        cf = float(c)
        sign = " - " if cf < 0 else (" + " if parts else "")
        parts.append(f"{sign}{abs(cf):.3f} \u00d7 {name}")
    rhs = "".join(parts) if parts else "0.000"
    return f"{target_name} = {rhs}"


def _is_ready(data: jasp.Dataset, opts: RegressionBaseOptions) -> bool:
    if not opts.target or opts.target not in data.columns:
        return False
    preds = [p for p in opts.predictors if p and p != opts.target and p in data.columns]
    return len(preds) >= 1


def _make_footnotes(texts: list[str], *, prefix: str = "fn") -> list[jasp.Footnote]:
    """Convert plain footnote strings into valid `jasp.Footnote` objects."""
    return [jasp.Footnote(id=f"{prefix}_{i}", text=t) for i, t in enumerate(texts) if t]


def _empty_summary_report(
    title: str,
    columns: list[jasp.TableColumn],
    message: str = "Please provide a target variable and at least one feature variable.",
) -> jasp.Report:
    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=columns,
        rows=[],
        footnotes=_make_footnotes([message], prefix="empty"),
    )
    return report


def _error_report(title: str, columns: list[jasp.TableColumn], message: str) -> jasp.Report:
    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=columns,
        rows=[],
        footnotes=_make_footnotes([message], prefix="err"),
    )
    report.callout("analysis_error", message, level="warning", title="Analysis Could Not Be Completed")
    return report


def _display_split_sizes(
    prep: PreparedSupervisedData,
    *,
    is_manual: bool,
    model_valid: str,
    no_of_folds: int,
) -> tuple[int, int | None, int]:
    """Return `(n_train_disp, n_val_disp, n_test_disp)` matching Classic JASP summary conventions."""
    if is_manual:
        return prep.n_train, None, prep.n_test
    if prep.uses_validation_split:
        return prep.n_train, prep.n_val, prep.n_test
    n_tv = prep.n_train_val
    if model_valid == "validationLeaveOneOut":
        return max(1, n_tv - 1), 1, prep.n_test
    k = max(2, min(int(no_of_folds), n_tv))
    n_v = max(1, n_tv // k)
    return max(1, n_tv - n_v), n_v, prep.n_test


def _safe_prepare_regression(
    data: jasp.Dataset,
    opts: RegressionBaseOptions,
    *,
    title: str,
    summary_columns: list[jasp.TableColumn],
    weight_col: str = "",
    uses_validation_split: bool = False,
    drop_first: bool = False,
    numeric_predictors_only: bool = False,
) -> tuple[PreparedSupervisedData | None, jasp.Report | None]:
    if not _is_ready(data, opts):
        return None, _empty_summary_report(title, summary_columns)
    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="regression",
            weight_col=weight_col,
            uses_validation_split=uses_validation_split,
            drop_first=drop_first,
            numeric_predictors_only=numeric_predictors_only,
        )
    except ValueError as exc:
        return None, _error_report(title, summary_columns, str(exc))
    return prep, None


# ---------------------------------------------------------------------------
# Module-level picklable KNN kernel class (required for TrainedModelArtifact)
# ---------------------------------------------------------------------------


_KNN_KERNEL_LABELS: dict[str, str] = {
    "rectangular": "Rectangular",
    "triangular": "Triangular",
    "epanechnikov": "Epanechnikov",
    "biweight": "Biweight",
    "triweight": "Triweight",
    "cos": "Cosine",
    "inv": "Inverse",
    "gaussian": "Gaussian",
    "rank": "Rank",
    "optimal": "Optimal",
}


class JaspKnnKernel:
    """Picklable JASP/kknn kernel weight callable for `KNeighborsRegressor`."""

    def __init__(self, kernel: str = "rectangular") -> None:
        self.kernel = kernel if kernel in _KNN_KERNEL_LABELS else "rectangular"

    def __call__(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64)
        orig_1d = d.ndim == 1
        if orig_1d:
            d = d.reshape(1, -1)

        n_q, k = d.shape
        if k == 0:
            return np.ones_like(d)

        if self.kernel == "rectangular":
            w = np.ones_like(d)
        elif self.kernel == "rank":
            # Linearly decreasing weights by distance rank (closest = k, farthest = 1)
            order = np.argsort(d, axis=1)
            ranks = np.empty_like(order)
            rows = np.arange(n_q)[:, None]
            ranks[rows, order] = np.arange(1, k + 1, dtype=np.int64)[None, :]
            w = (k + 1.0 - ranks).astype(np.float64)
        elif self.kernel == "optimal":
            # Samworth (2012) asymptotically optimal rank weights (d=2 closed form)
            order = np.argsort(d, axis=1)
            ranks = np.empty_like(order)
            rows = np.arange(n_q)[:, None]
            ranks[rows, order] = np.arange(1, k + 1, dtype=np.int64)[None, :]
            w = (2.0 * k - 2.0 * ranks + 1.0) / float(k)
        else:
            # Normalize distances to u in [0, 1) so k-th neighbor does not identically collapse to 0
            d_max = np.max(d, axis=1, keepdims=True)
            denom = np.where(d_max > 1e-12, d_max * 1.0001, 1.0)
            u = np.where(d_max > 1e-12, np.clip(d / denom, 0.0, 1.0), 0.0)

            if self.kernel == "triangular":
                w = np.maximum(1.0 - u, 0.0)
            elif self.kernel == "epanechnikov":
                w = 0.75 * np.maximum(1.0 - u * u, 0.0)
            elif self.kernel == "biweight":
                w = (15.0 / 16.0) * np.maximum(1.0 - u * u, 0.0) ** 2
            elif self.kernel == "triweight":
                w = (35.0 / 32.0) * np.maximum(1.0 - u * u, 0.0) ** 3
            elif self.kernel == "cos":
                w = np.maximum(np.cos(u * (np.pi / 2.0)), 0.0)
            elif self.kernel == "inv":
                w = 1.0 / np.maximum(u, 1e-3)
            elif self.kernel == "gaussian":
                w = np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)
            else:
                w = np.ones_like(d)

        # Guarantee every query row has a strictly positive weight sum
        row_sums = np.sum(w, axis=1, keepdims=True)
        bad = (~np.isfinite(row_sums)) | (row_sums <= 1e-15)
        if np.any(bad):
            w = np.where(bad, 1.0, w)
        return w.ravel() if orig_1d else w


def _eval_knn_kernel_curve(kernel: str, u: np.ndarray) -> np.ndarray:
    """Evaluate normalized kernel curve w(u) / w(u_0) on u in [0.001, 1]."""
    if kernel == "rectangular":
        raw = np.ones_like(u)
    elif kernel == "triangular":
        raw = np.maximum(1.0 - u, 0.0)
    elif kernel == "epanechnikov":
        raw = 0.75 * np.maximum(1.0 - u * u, 0.0)
    elif kernel == "biweight":
        raw = (15.0 / 16.0) * np.maximum(1.0 - u * u, 0.0) ** 2
    elif kernel == "triweight":
        raw = (35.0 / 32.0) * np.maximum(1.0 - u * u, 0.0) ** 3
    elif kernel == "cos":
        raw = np.maximum(np.cos(u * (np.pi / 2.0)), 0.0)
    elif kernel == "inv":
        raw = 1.0 / np.maximum(u, 1e-3)
    elif kernel == "gaussian":
        raw = np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)
    elif kernel == "rank":
        raw = np.maximum(1.0 - u, 0.0)
    elif kernel == "optimal":
        raw = np.maximum(1.0 - u, 0.0)
    else:
        raw = np.ones_like(u)
    w0 = float(raw[0]) if raw.size > 0 and np.isfinite(raw[0]) and abs(raw[0]) > 1e-12 else 1.0
    return raw / w0


# ---------------------------------------------------------------------------
# 1. Boosting Regression (`mlRegressionBoosting`)
# ---------------------------------------------------------------------------


class BoostingRegressionOptions(RegressionBaseOptions):
    """Options for Boosting Regression (`mlRegressionBoosting.qml`)."""

    shrinkage: float = Field(default=0.1, alias="shrinkage")
    interaction_depth: int = Field(default=1, alias="interactionDepth")
    min_observations_in_node: int = Field(default=10, alias="minObservationsInNode")
    bagging_fraction: float = Field(default=50.0, alias="baggingFraction")
    distance: str = Field(default="gaussian", alias="distance")
    no_of_trees: int = Field(default=100, alias="noOfTrees")
    max_trees: int = Field(default=100, alias="maxTrees")

    out_of_bag_improvement_plot: bool = Field(default=False, alias="outOfBagImprovementPlot")
    deviance_plot: bool = Field(default=False, alias="deviancePlot")
    relative_influence_plot: bool = Field(default=False, alias="relativeInfluencePlot")


_BOOSTING_LOSS_MAP: dict[str, tuple[str, str]] = {
    "gaussian": ("squared_error", "Gaussian"),
    "laplace": ("absolute_error", "Laplace"),
    "tdist": ("huber", "t"),
}


@jasp.step(cache="auto")
def _fit_boosting_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    *,
    model_optimization: str,
    model_valid: str,
    no_of_folds: int,
    uses_validation_split: bool,
    no_of_trees: int,
    max_trees: int,
    shrinkage: float,
    interaction_depth: int,
    min_observations_in_node: int,
    bagging_fraction: float,
    distance: str,
    seed: int,
) -> dict[str, Any]:
    loss, dist_label = _BOOSTING_LOSS_MAP.get(distance, ("squared_error", "Gaussian"))
    lr = float(np.clip(shrinkage, 1e-4, 1.0))
    max_depth = max(1, int(interaction_depth))
    subsample = float(np.clip(bagging_fraction, 0.1, 1.0))

    n_base = int(X_train.shape[0]) if (model_optimization == "manual" or uses_validation_split) else int(X_train_val.shape[0])
    max_feasible_leaf = max(1, int(np.floor(n_base * subsample * 0.5)))
    requested_leaf = max(1, int(min_observations_in_node))
    min_leaf = min(requested_leaf, max_feasible_leaf)
    clamped_leaf = min_leaf < requested_leaf

    def _make_gbr(n_est: int, rs: int) -> GradientBoostingRegressor:
        return GradientBoostingRegressor(
            loss=loss,
            learning_rate=lr,
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            subsample=subsample,
            random_state=rs,
        )

    is_manual = model_optimization == "manual"
    val_curve: list[float] | None = None
    val_label = "Validation set"
    valid_mse: float | None = None

    if is_manual:
        best_trees = max(1, min(5000, int(no_of_trees)))
        model = _make_gbr(best_trees, seed).fit(X_train, y_train)
        train_curve = np.asarray(model.train_score_, dtype=np.float64).tolist()
        if subsample < 1.0 and hasattr(model, "oob_improvement_"):
            oob_improve = np.asarray(model.oob_improvement_, dtype=np.float64).tolist()
            oob_is_fallback = False
        else:
            ts = np.asarray(model.train_score_, dtype=np.float64)
            oob_improve = (-np.diff(ts, prepend=ts[0])).tolist() if ts.size else []
            oob_is_fallback = True
    elif uses_validation_split:
        n_max = max(3, min(5000, int(max_trees)))
        full_model = _make_gbr(n_max, seed).fit(X_train, y_train)
        jasp.check_cancelled()
        val_mses = [_mse(y_val, pred) for pred in full_model.staged_predict(X_val)]
        train_mses = [_mse(y_train, pred) for pred in full_model.staged_predict(X_train)]
        best_trees = int(np.argmin(val_mses)) + 1
        model = _make_gbr(best_trees, seed).fit(X_train, y_train)
        valid_mse = _mse(y_val, model.predict(X_val))
        train_curve = train_mses
        val_curve = val_mses
        val_label = "Validation set"
        if subsample < 1.0 and hasattr(full_model, "oob_improvement_"):
            oob_improve = np.asarray(full_model.oob_improvement_, dtype=np.float64).tolist()
            oob_is_fallback = False
        else:
            ts = np.asarray(full_model.train_score_, dtype=np.float64)
            oob_improve = (-np.diff(ts, prepend=ts[0])).tolist() if ts.size else []
            oob_is_fallback = True
    else:
        n_max = max(3, min(5000, int(max_trees)))
        splits = make_cv_splits(
            X_train_val,
            y_train_val,
            task="regression",
            model_valid=model_valid,
            no_of_folds=no_of_folds,
            seed=seed,
        )
        fold_val_curves = np.zeros((len(splits), n_max), dtype=np.float64)
        for f_i, (tr_i, va_i) in enumerate(splits):
            jasp.check_cancelled()
            fold_leaf = min(min_leaf, max(1, int(np.floor(tr_i.size * subsample * 0.5))))
            f_mod = GradientBoostingRegressor(
                loss=loss,
                learning_rate=lr,
                n_estimators=n_max,
                max_depth=max_depth,
                min_samples_leaf=fold_leaf,
                subsample=subsample,
                random_state=seed + f_i,
            ).fit(X_train_val[tr_i], y_train_val[tr_i])
            for t_i, pred in enumerate(f_mod.staged_predict(X_train_val[va_i])):
                fold_val_curves[f_i, t_i] = _mse(y_train_val[va_i], pred)
        cv_curve = np.mean(fold_val_curves, axis=0)
        best_trees = int(np.argmin(cv_curve)) + 1
        full_model = _make_gbr(n_max, seed).fit(X_train_val, y_train_val)
        model = _make_gbr(best_trees, seed).fit(X_train_val, y_train_val)
        valid_mse = float(cv_curve[best_trees - 1])
        train_curve = [_mse(y_train_val, p) for p in full_model.staged_predict(X_train_val)]
        val_curve = cv_curve.tolist()
        val_label = "Cross-validation"
        if subsample < 1.0 and hasattr(full_model, "oob_improvement_"):
            oob_improve = np.asarray(full_model.oob_improvement_, dtype=np.float64).tolist()
            oob_is_fallback = False
        else:
            ts = np.asarray(full_model.train_score_, dtype=np.float64)
            oob_improve = (-np.diff(ts, prepend=ts[0])).tolist() if ts.size else []
            oob_is_fallback = True

    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel()
    feat_imp = np.asarray(model.feature_importances_, dtype=np.float64).ravel()

    return {
        "estimator": model,
        "best_trees": int(best_trees),
        "shrinkage": lr,
        "dist_label": dist_label,
        "valid_mse": _safe_float(valid_mse),
        "test_pred": test_pred,
        "all_pred": all_pred,
        "feature_importances": feat_imp,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "val_label": val_label,
        "oob_improve": oob_improve,
        "oob_is_fallback": oob_is_fallback,
        "clamped_leaf": clamped_leaf,
        "min_leaf": int(min_leaf),
    }


def _boosting_summary_columns(is_manual: bool) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="trees", label="Trees", type="int"),
        jasp.TableColumn(key="shrinkage", label="Shrinkage", type="number"),
        jasp.TableColumn(key="distribution", label="Loss function", type="string"),
        jasp.TableColumn(key="n_train", label="n(Train)", type="int"),
    ]
    if not is_manual:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="valid_mse", label="Validation MSE", type="number"))
    cols.append(jasp.TableColumn(key="test_mse", label="Test MSE", type="number"))
    return cols


@jasp.analysis("mlRegressionBoosting")
def ml_regression_boosting(data: jasp.Dataset, opts: BoostingRegressionOptions) -> jasp.Report:
    """Gradient Boosting Regression."""
    title = "Model Summary: Boosting Regression"
    is_manual = opts.model_optimization == "manual"
    summary_cols = _boosting_summary_columns(is_manual)

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        uses_validation_split=not is_manual,
    )
    if err is not None:
        return err
    assert prep is not None

    bag_frac = coerce_percent_fraction(opts.bagging_fraction, 0.50)
    seed = effective_seed(opts.set_seed, opts.seed)

    fit = _fit_boosting_step(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        model_optimization=opts.model_optimization,
        model_valid=opts.model_valid,
        no_of_folds=opts.no_of_folds,
        uses_validation_split=prep.uses_validation_split,
        no_of_trees=opts.no_of_trees,
        max_trees=opts.max_trees,
        shrinkage=opts.shrinkage,
        interaction_depth=opts.interaction_depth,
        min_observations_in_node=opts.min_observations_in_node,
        bagging_fraction=bag_frac,
        distance=opts.distance,
        seed=seed,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))
    n_tr_d, n_va_d, n_te_d = _display_split_sizes(
        prep, is_manual=is_manual, model_valid=opts.model_valid, no_of_folds=opts.no_of_folds
    )

    row: dict[str, Any] = {
        "trees": fit["best_trees"],
        "shrinkage": _safe_float(fit["shrinkage"]),
        "distribution": fit["dist_label"],
        "n_train": n_tr_d,
        "n_test": n_te_d,
        "test_mse": test_mse,
    }
    if not is_manual:
        row["n_valid"] = n_va_d
        row["valid_mse"] = fit["valid_mse"]

    footnotes: list[str] = list(prep.warnings)
    if not is_manual:
        criterion = "validation set mean squared error" if prep.uses_validation_split else "cross-validated mean squared error"
        footnotes.append(f"The model is optimized with respect to the {criterion}.")
    if fit["clamped_leaf"]:
        footnotes.append(
            f"Minimum observations in terminal node was adjusted to {fit['min_leaf']} to fit the bagged training sample size."
        )

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="Boosting Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={
            "trees": fit["best_trees"],
            "shrinkage": fit["shrinkage"],
            "depth": opts.interaction_depth,
            "loss": fit["dist_label"],
        },
    )

    if opts.out_of_bag_improvement_plot:
        oob_vals = fit["oob_improve"]
        if len(oob_vals) >= 1:
            xs = list(range(1, len(oob_vals) + 1))
            y_label = (
                "Training Loss Improvement"
                if fit["oob_is_fallback"]
                else f"OOB Change in {fit['dist_label']} Deviance"
            )
            chart = plot_line_curve(
                {"Improvement": (xs, oob_vals)},
                x_title="Number of Trees",
                y_title=y_label,
                show_legend=False,
                show_points=len(xs) <= 10,
                optimal_x=float(fit["best_trees"]) if not is_manual else None,
                optimal_label=f"Selected = {fit['best_trees']}",
            )
            report.plot("oob_improvement", "Out-of-bag Improvement Plot", chart)

    if opts.deviance_plot:
        train_c: list[float] = fit["train_curve"]
        xs = list(range(1, len(train_c) + 1))
        series: dict[str, tuple[list[float], list[float]]] = {"Training set": (xs, train_c)}
        if fit["val_curve"] is not None:
            vc: list[float] = fit["val_curve"]
            series[fit["val_label"]] = (list(range(1, len(vc) + 1)), vc)
        chart = plot_line_curve(
            series,
            x_title="Number of Trees",
            y_title=f"{fit['dist_label']} Deviance / MSE",
            legend_title="Set",
            show_legend=len(series) > 1,
            show_points=len(xs) <= 10,
            optimal_x=float(fit["best_trees"]) if not is_manual else None,
            optimal_label=f"Optimal = {fit['best_trees']}",
        )
        report.plot("deviance", "Deviance Plot", chart)

    if opts.relative_influence_plot:
        rel_pairs = _aggregate_encoded_importances(
            fit["feature_importances"],
            prep.predictor_names,
            prep.feature_schema["feature_col_groups"],
            normalize_pct=True,
        )
        chart = plot_bar_importance(
            [p[0] for p in rel_pairs],
            [p[1] for p in rel_pairs],
            x_title="Relative Influence (%)",
        )
        report.plot("relative_influence", "Relative Influence Plot", chart)

    return report


# ---------------------------------------------------------------------------
# 2. Decision Tree Regression (`mlRegressionDecisionTree`)
# ---------------------------------------------------------------------------


class DecisionTreeRegressionOptions(RegressionBaseOptions):
    """Options for Decision Tree Regression (`mlRegressionDecisionTree.qml`)."""

    min_observations_for_split: int = Field(default=20, alias="minObservationsForSplit")
    min_observations_in_node: int = Field(default=7, alias="minObservationsInNode")
    interaction_depth: int = Field(default=30, alias="interactionDepth")
    complexity_parameter: float = Field(default=0.01, alias="complexityParameter")
    max_complexity_parameter: float = Field(default=1.0, alias="maxComplexityParameter")

    splits_table: bool = Field(default=False, alias="splitsTable")
    splits_tree_table: bool = Field(default=True, alias="splitsTreeTable")
    optim_plot: bool = Field(default=False, alias="optimPlot")
    decision_tree_plot: bool = Field(default=False, alias="decisionTreePlot")


@jasp.step(cache="auto")
def _fit_decision_tree_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    *,
    model_optimization: str,
    model_valid: str,
    no_of_folds: int,
    uses_validation_split: bool,
    interaction_depth: int,
    min_observations_for_split: int,
    min_observations_in_node: int,
    complexity_parameter: float,
    max_complexity_parameter: float,
    seed: int,
) -> dict[str, Any]:
    max_depth = max(1, int(interaction_depth))
    min_split = max(2, int(min_observations_for_split))
    min_leaf = max(1, int(min_observations_in_node))

    def _make_dt(alpha: float, rs: int) -> DecisionTreeRegressor:
        return DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_split,
            min_samples_leaf=min_leaf,
            ccp_alpha=max(0.0, float(alpha)),
            random_state=rs,
        )

    is_manual = model_optimization == "manual"
    alpha_grid: list[float] = []
    train_mse_curve: list[float] = []
    val_mse_curve: list[float] = []
    valid_mse: float | None = None

    if is_manual:
        best_alpha = max(0.0, float(complexity_parameter))
        model = _make_dt(best_alpha, seed).fit(X_train, y_train)
    else:
        max_cp = max(0.01, float(max_complexity_parameter))
        X_fit = X_train if uses_validation_split else X_train_val
        y_fit = y_train if uses_validation_split else y_train_val
        base_tree = _make_dt(0.0, seed)
        path = base_tree.cost_complexity_pruning_path(X_fit, y_fit)
        raw_alphas = np.asarray(path.ccp_alphas, dtype=np.float64)
        raw_alphas = np.maximum(raw_alphas, 0.0)
        in_range = raw_alphas[raw_alphas <= max_cp]
        cand = np.unique(np.concatenate([[0.0], in_range, [max_cp]]))
        if cand.size < 4:
            cand = np.unique(np.concatenate([cand, np.linspace(0.0, max_cp, 15)]))
        if cand.size > 40:
            idx = np.unique(np.round(np.linspace(0, cand.size - 1, 40)).astype(int))
            cand = cand[idx]

        alpha_grid = [float(a) for a in cand]
        if uses_validation_split:
            for a in alpha_grid:
                jasp.check_cancelled()
                m = _make_dt(a, seed).fit(X_train, y_train)
                train_mse_curve.append(_mse(y_train, m.predict(X_train)))
                val_mse_curve.append(_mse(y_val, m.predict(X_val)))
            best_idx = int(np.argmin(val_mse_curve))
            best_alpha = alpha_grid[best_idx]
            model = _make_dt(best_alpha, seed).fit(X_train, y_train)
            valid_mse = _mse(y_val, model.predict(X_val))
        else:
            splits = make_cv_splits(
                X_train_val,
                y_train_val,
                task="regression",
                model_valid=model_valid,
                no_of_folds=no_of_folds,
                seed=seed,
            )
            for a in alpha_grid:
                jasp.check_cancelled()
                f_val = []
                f_tr = []
                for f_i, (tr_i, va_i) in enumerate(splits):
                    m = _make_dt(a, seed + f_i).fit(X_train_val[tr_i], y_train_val[tr_i])
                    f_tr.append(_mse(y_train_val[tr_i], m.predict(X_train_val[tr_i])))
                    f_val.append(_mse(y_train_val[va_i], m.predict(X_train_val[va_i])))
                train_mse_curve.append(float(np.mean(f_tr)))
                val_mse_curve.append(float(np.mean(f_val)))
            best_idx = int(np.argmin(val_mse_curve))
            best_alpha = alpha_grid[best_idx]
            model = _make_dt(best_alpha, seed).fit(X_train_val, y_train_val)
            valid_mse = float(val_mse_curve[best_idx])

    tree = model.tree_
    n_splits = int(np.sum(tree.children_left != tree.children_right))
    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel()

    return {
        "estimator": model,
        "best_alpha": float(best_alpha),
        "n_splits": n_splits,
        "valid_mse": _safe_float(valid_mse),
        "test_pred": test_pred,
        "all_pred": all_pred,
        "alpha_grid": alpha_grid,
        "train_mse_curve": train_mse_curve,
        "val_mse_curve": val_mse_curve,
    }


def _extract_tree_splits(model: DecisionTreeRegressor, encoded_names: list[str]) -> list[dict[str, Any]]:
    tree = model.tree_
    n_root = max(1, int(tree.n_node_samples[0]))
    rows: list[dict[str, Any]] = []
    for node_id in range(tree.node_count):
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == right:
            continue
        f_idx = int(tree.feature[node_id])
        fname = encoded_names[f_idx] if 0 <= f_idx < len(encoded_names) else f"X{f_idx}"
        n_node = int(tree.n_node_samples[node_id])
        n_l = int(tree.n_node_samples[left])
        n_r = int(tree.n_node_samples[right])
        imp_node = float(tree.impurity[node_id])
        imp_l = float(tree.impurity[left])
        imp_r = float(tree.impurity[right])
        improvement = (n_node / n_root) * (imp_node - (n_l / max(1, n_node)) * imp_l - (n_r / max(1, n_node)) * imp_r)
        rows.append(
            {
                "feature": fname,
                "obs": n_node,
                "threshold": _safe_float(tree.threshold[node_id]),
                "improvement": _safe_float(max(0.0, improvement)),
            }
        )
    return rows


def _decision_tree_summary_columns(is_manual: bool) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="penalty", label="Complexity penalty", type="number"),
        jasp.TableColumn(key="splits", label="Splits", type="int"),
        jasp.TableColumn(key="n_train", label="n(Train)", type="int"),
    ]
    if not is_manual:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="valid_mse", label="Validation MSE", type="number"))
    cols.append(jasp.TableColumn(key="test_mse", label="Test MSE", type="number"))
    return cols


@jasp.analysis("mlRegressionDecisionTree")
def ml_regression_decision_tree(data: jasp.Dataset, opts: DecisionTreeRegressionOptions) -> jasp.Report:
    """Decision Tree Regression."""
    title = "Model Summary: Decision Tree Regression"
    is_manual = opts.model_optimization == "manual"
    summary_cols = _decision_tree_summary_columns(is_manual)

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        uses_validation_split=not is_manual,
    )
    if err is not None:
        return err
    assert prep is not None

    seed = effective_seed(opts.set_seed, opts.seed)
    fit = _fit_decision_tree_step(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        model_optimization=opts.model_optimization,
        model_valid=opts.model_valid,
        no_of_folds=opts.no_of_folds,
        uses_validation_split=prep.uses_validation_split,
        interaction_depth=opts.interaction_depth,
        min_observations_for_split=opts.min_observations_for_split,
        min_observations_in_node=opts.min_observations_in_node,
        complexity_parameter=opts.complexity_parameter,
        max_complexity_parameter=opts.max_complexity_parameter,
        seed=seed,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))
    n_tr_d, n_va_d, n_te_d = _display_split_sizes(
        prep, is_manual=is_manual, model_valid=opts.model_valid, no_of_folds=opts.no_of_folds
    )

    row: dict[str, Any] = {
        "penalty": _safe_float(fit["best_alpha"]),
        "splits": fit["n_splits"],
        "n_train": n_tr_d,
        "n_test": n_te_d,
        "test_mse": test_mse,
    }
    if not is_manual:
        row["n_valid"] = n_va_d
        row["valid_mse"] = fit["valid_mse"]

    footnotes: list[str] = list(prep.warnings)
    if not is_manual:
        footnotes.append("The model is optimized with respect to the validation set mean squared error.")

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="Decision Tree Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={
            "ccp_alpha": fit["best_alpha"],
            "max_depth": opts.interaction_depth,
            "splits": fit["n_splits"],
        },
    )

    encoded_names: list[str] = prep.feature_schema["encoded_feature_names"]

    if opts.splits_table:
        split_rows = _extract_tree_splits(fit["estimator"], encoded_names)
        sp_footnotes = [] if split_rows else ["No splits were made in the tree."]
        report.table(
            "splits_table",
            title="Splits in Tree",
            columns=[
                jasp.TableColumn(key="feature", label="Feature", type="string"),
                jasp.TableColumn(key="obs", label="Obs. in Split", type="int"),
                jasp.TableColumn(key="threshold", label="Split Point", type="number"),
                jasp.TableColumn(key="improvement", label="Improvement", type="number"),
            ],
            rows=split_rows,
            footnotes=_make_footnotes(sp_footnotes, prefix="splits"),
        )

    if opts.optim_plot and not is_manual and fit["alpha_grid"]:
        val_lbl = "Validation set" if prep.uses_validation_split else "Cross-validation"
        chart = plot_line_curve(
            {
                val_lbl: (fit["alpha_grid"], fit["val_mse_curve"]),
                "Training set": (fit["alpha_grid"], fit["train_mse_curve"]),
            },
            x_title="Complexity Parameter (ccp_alpha)",
            y_title="Mean Squared Error",
            legend_title="Set",
            show_legend=True,
            show_points=len(fit["alpha_grid"]) <= 15,
            optimal_x=fit["best_alpha"],
            optimal_label=f"Optimal = {fit['best_alpha']:.4g}",
        )
        report.plot("optim_plot", "Mean Squared Error Plot", chart)

    if opts.decision_tree_plot:
        chart = plot_decision_tree(fit["estimator"], encoded_names)
        report.plot("decision_tree", "Decision Tree Plot", chart)

    return report


# ---------------------------------------------------------------------------
# 3. K-Nearest Neighbors Regression (`mlRegressionKnn`)
# ---------------------------------------------------------------------------


class KnnRegressionOptions(RegressionBaseOptions):
    """Options for K-Nearest Neighbors Regression (`mlRegressionKnn.qml`)."""

    weights: str = Field(default="rectangular", alias="weights")
    distance_parameter_manual: float = Field(default=2.0, alias="distanceParameterManual")
    no_of_nearest_neighbours: int = Field(default=3, alias="noOfNearestNeighbours")
    max_nearest_neighbors: int = Field(default=10, alias="maxNearestNeighbors")

    error_vs_k_plot: bool = Field(default=False, alias="errorVsKPlot")
    weights_plot: bool = Field(default=False, alias="weightsPlot")

    @field_validator("distance_parameter_manual", mode="before")
    @classmethod
    def _coerce_distance_param(cls, v: Any) -> float:
        if v is None or v == "":
            return 2.0
        try:
            return max(1.0, float(v))
        except (TypeError, ValueError):
            return 2.0


@jasp.step(cache="auto")
def _fit_knn_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    *,
    model_optimization: str,
    model_valid: str,
    no_of_folds: int,
    uses_validation_split: bool,
    no_of_nearest_neighbours: int,
    max_nearest_neighbors: int,
    kernel_name: str,
    distance_p: float,
    seed: int,
) -> dict[str, Any]:
    p_dist = max(1.0, float(distance_p))
    kernel = JaspKnnKernel(kernel_name)

    def _make_knn(k_val: int) -> KNeighborsRegressor:
        return KNeighborsRegressor(
            n_neighbors=k_val,
            weights=kernel,
            metric="minkowski",
            p=p_dist,
        )

    is_manual = model_optimization == "manual"
    k_grid: list[int] = []
    train_mse_curve: list[float] = []
    val_mse_curve: list[float] = []
    valid_mse: float | None = None

    if is_manual:
        best_k = max(1, min(int(no_of_nearest_neighbours), int(X_train.shape[0])))
        model = _make_knn(best_k).fit(X_train, y_train)
    elif uses_validation_split:
        k_upper = max(1, min(int(max_nearest_neighbors), max(1, int(X_train.shape[0]) - 1)))
        k_grid = list(range(1, k_upper + 1))
        for k_val in k_grid:
            jasp.check_cancelled()
            m = _make_knn(k_val).fit(X_train, y_train)
            val_mse_curve.append(_mse(y_val, m.predict(X_val)))
            train_mse_curve.append(_mse(y_train, m.predict(X_train)))
        best_idx = int(np.argmin(val_mse_curve))
        best_k = k_grid[best_idx]
        model = _make_knn(best_k).fit(X_train, y_train)
        valid_mse = float(val_mse_curve[best_idx])
    else:
        splits = make_cv_splits(
            X_train_val,
            y_train_val,
            task="regression",
            model_valid=model_valid,
            no_of_folds=no_of_folds,
            seed=seed,
        )
        min_fold_train = min(int(tr_i.size) for tr_i, _ in splits)
        k_upper = max(1, min(int(max_nearest_neighbors), max(1, min_fold_train)))
        k_grid = list(range(1, k_upper + 1))
        for k_val in k_grid:
            jasp.check_cancelled()
            fold_mses: list[float] = []
            for tr_i, va_i in splits:
                m = _make_knn(k_val).fit(X_train_val[tr_i], y_train_val[tr_i])
                fold_mses.append(_mse(y_train_val[va_i], m.predict(X_train_val[va_i])))
            val_mse_curve.append(float(np.mean(fold_mses)))
        best_idx = int(np.argmin(val_mse_curve))
        best_k = k_grid[best_idx]
        model = _make_knn(best_k).fit(X_train_val, y_train_val)
        valid_mse = float(val_mse_curve[best_idx])

    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel()

    return {
        "estimator": model,
        "best_k": int(best_k),
        "kernel_name": kernel.kernel,
        "distance_p": p_dist,
        "valid_mse": _safe_float(valid_mse),
        "test_pred": test_pred,
        "all_pred": all_pred,
        "k_grid": k_grid,
        "train_mse_curve": train_mse_curve,
        "val_mse_curve": val_mse_curve,
    }


def _knn_summary_columns(is_manual: bool) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="nn", label="Nearest neighbors", type="int"),
        jasp.TableColumn(key="weights", label="Weights", type="string"),
        jasp.TableColumn(key="distance", label="Distance", type="string"),
        jasp.TableColumn(key="n_train", label="n(Train)", type="int"),
    ]
    if not is_manual:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="valid_mse", label="Validation MSE", type="number"))
    cols.append(jasp.TableColumn(key="test_mse", label="Test MSE", type="number"))
    return cols


@jasp.analysis("mlRegressionKnn")
def ml_regression_knn(data: jasp.Dataset, opts: KnnRegressionOptions) -> jasp.Report:
    """K-Nearest Neighbors Regression."""
    title = "Model Summary: K-Nearest Neighbors Regression"
    is_manual = opts.model_optimization == "manual"
    summary_cols = _knn_summary_columns(is_manual)

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        uses_validation_split=not is_manual,
    )
    if err is not None:
        return err
    assert prep is not None

    seed = effective_seed(opts.set_seed, opts.seed)
    fit = _fit_knn_step(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        model_optimization=opts.model_optimization,
        model_valid=opts.model_valid,
        no_of_folds=opts.no_of_folds,
        uses_validation_split=prep.uses_validation_split,
        no_of_nearest_neighbours=opts.no_of_nearest_neighbours,
        max_nearest_neighbors=opts.max_nearest_neighbors,
        kernel_name=opts.weights,
        distance_p=opts.distance_parameter_manual,
        seed=seed,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))
    n_tr_d, n_va_d, n_te_d = _display_split_sizes(
        prep, is_manual=is_manual, model_valid=opts.model_valid, no_of_folds=opts.no_of_folds
    )

    p_val = fit["distance_p"]
    dist_str = "Manhattan" if abs(p_val - 1.0) < 1e-9 else ("Euclidean" if abs(p_val - 2.0) < 1e-9 else f"Minkowski (p={p_val:g})")
    kernel_label = _KNN_KERNEL_LABELS.get(fit["kernel_name"], fit["kernel_name"])

    row: dict[str, Any] = {
        "nn": fit["best_k"],
        "weights": kernel_label,
        "distance": dist_str,
        "n_train": n_tr_d,
        "n_test": n_te_d,
        "test_mse": test_mse,
    }
    if not is_manual:
        row["n_valid"] = n_va_d
        row["valid_mse"] = fit["valid_mse"]

    footnotes: list[str] = list(prep.warnings)
    if not is_manual:
        criterion = "validation set mean squared error" if prep.uses_validation_split else "cross-validated mean squared error"
        footnotes.append(f"The model is optimized with respect to the {criterion}.")

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="K-Nearest Neighbors Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={
            "k": fit["best_k"],
            "kernel": fit["kernel_name"],
            "distance": dist_str,
        },
    )

    if opts.error_vs_k_plot and not is_manual and fit["k_grid"]:
        series: dict[str, tuple[list[int], list[float]]] = {}
        if prep.uses_validation_split and fit["train_mse_curve"]:
            series["Validation set"] = (fit["k_grid"], fit["val_mse_curve"])
            series["Training set"] = (fit["k_grid"], fit["train_mse_curve"])
        else:
            series["Cross-validation"] = (fit["k_grid"], fit["val_mse_curve"])
        chart = plot_line_curve(
            series,  # type: ignore[arg-type]
            x_title="Number of Nearest Neighbors (k)",
            y_title="Mean Squared Error",
            legend_title="Set",
            show_legend=True,
            show_points=len(fit["k_grid"]) <= 20,
            optimal_x=float(fit["best_k"]),
            optimal_label=f"Optimal k = {fit['best_k']}",
        )
        report.plot("error_vs_k", "Mean Squared Error Plot", chart)

    if opts.weights_plot:
        u_grid = np.linspace(0.001, 1.0, 120)
        w_vals = _eval_knn_kernel_curve(fit["kernel_name"], u_grid)
        chart = plot_line_curve(
            {kernel_label: (u_grid, w_vals)},
            x_title="Normalized Distance (d)",
            y_title="Relative Weight w(d)",
            show_legend=False,
        )
        report.plot("weights_plot", f"{kernel_label} Weight Function", chart)

    return report


# ---------------------------------------------------------------------------
# 4. Linear Regression (`mlRegressionLinear`)
# ---------------------------------------------------------------------------


class LinearRegressionOptions(RegressionBaseOptions):
    """Options for Linear Regression (`mlRegressionLinear.qml`)."""

    model_optimization: str = Field(default="manual", alias="modelOptimization")
    weights: str = Field(default="", alias="weights")
    intercept: bool = Field(default=True, alias="intercept")

    coef_table: bool = Field(default=False, alias="coefTable")
    coef_table_conf_int: bool = Field(default=False, alias="coefTableConfInt")
    coef_table_conf_int_level: float = Field(default=95.0, alias="coefTableConfIntLevel")
    formula: bool = Field(default=False, alias="formula")


@jasp.step(cache="auto")
def _fit_linear_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    weights_train: np.ndarray | None,
    *,
    intercept: bool,
) -> dict[str, Any]:
    model = LinearRegression(fit_intercept=intercept)
    if weights_train is not None:
        model.fit(X_train, y_train, sample_weight=weights_train)
    else:
        model.fit(X_train, y_train)

    n = int(X_train.shape[0])
    if intercept:
        Z = np.column_stack([np.ones(n, dtype=np.float64), X_train])
        beta = np.concatenate([[float(model.intercept_)], np.asarray(model.coef_, dtype=np.float64).ravel()])
    else:
        Z = X_train
        beta = np.asarray(model.coef_, dtype=np.float64).ravel()

    y_hat_tr = np.asarray(model.predict(X_train), dtype=np.float64).ravel()
    resid = y_train - y_hat_tr

    if weights_train is not None:
        w = np.asarray(weights_train, dtype=np.float64).ravel()
        w_sum = float(np.sum(w))
        y_mean = float(np.sum(w * y_train) / w_sum) if w_sum > 0 else float(np.mean(y_train))
        rss = float(np.sum(w * resid * resid))
        tss = float(np.sum(w * (y_train - y_mean) ** 2)) if intercept else float(np.sum(w * y_train * y_train))
        xtwx = Z.T @ (w[:, None] * Z)
    else:
        y_mean = float(np.mean(y_train))
        rss = float(np.sum(resid * resid))
        tss = float(np.sum((y_train - y_mean) ** 2)) if intercept else float(np.sum(y_train * y_train))
        xtwx = Z.T @ Z

    rank = int(np.linalg.matrix_rank(Z))
    df_resid = n - rank

    se = np.full(beta.size, np.nan, dtype=np.float64)
    t_vals = np.full(beta.size, np.nan, dtype=np.float64)
    p_vals = np.full(beta.size, np.nan, dtype=np.float64)

    if df_resid > 0:
        sigma2 = rss / float(df_resid)
        cov = sigma2 * np.linalg.pinv(xtwx)
        diag = np.maximum(np.diag(cov), 0.0)
        se = np.sqrt(diag)
        with np.errstate(divide="ignore", invalid="ignore"):
            valid_se = se > 1e-15
            t_vals[valid_se] = beta[valid_se] / se[valid_se]
            p_vals[valid_se] = 2.0 * stats.t.sf(np.abs(t_vals[valid_se]), df=df_resid)

    r_squared = float(1.0 - rss / tss) if tss > 1e-15 else None
    if r_squared is not None and df_resid > 0:
        denom_df = n - (1 if intercept else 0)
        adj_r_squared: float | None = float(1.0 - (1.0 - r_squared) * (denom_df / float(df_resid)))
    else:
        adj_r_squared = None

    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel()

    return {
        "estimator": model,
        "beta": beta,
        "se": se,
        "t_vals": t_vals,
        "p_vals": p_vals,
        "df_resid": int(df_resid),
        "r_squared": _safe_float(r_squared),
        "adj_r_squared": _safe_float(adj_r_squared),
        "test_pred": test_pred,
        "all_pred": all_pred,
    }


def _linear_summary_columns() -> list[jasp.TableColumn]:
    return [
        jasp.TableColumn(key="n_train", label="n(Train)", type="int"),
        jasp.TableColumn(key="n_test", label="n(Test)", type="int"),
        jasp.TableColumn(key="test_mse", label="Test MSE", type="number"),
        jasp.TableColumn(key="r_squared", label="R\u00b2", type="number"),
        jasp.TableColumn(key="adj_r_squared", label="Adjusted R\u00b2", type="number"),
    ]


@jasp.analysis("mlRegressionLinear")
def ml_regression_linear(data: jasp.Dataset, opts: LinearRegressionOptions) -> jasp.Report:
    """Linear Regression (OLS / WLS)."""
    title = "Model Summary: Linear Regression"
    summary_cols = _linear_summary_columns()

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        weight_col=opts.weights,
        uses_validation_split=False,
        drop_first=True,
    )
    if err is not None:
        return err
    assert prep is not None

    fit = _fit_linear_step(
        prep.X_train,
        prep.y_train,
        prep.X_test,
        prep.X_all,
        prep.weights_train,
        intercept=opts.intercept,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[
            {
                "n_train": prep.n_train,
                "n_test": prep.n_test,
                "test_mse": test_mse,
                "r_squared": fit["r_squared"],
                "adj_r_squared": fit["adj_r_squared"],
            }
        ],
        footnotes=_make_footnotes(list(prep.warnings), prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="Linear Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={"intercept": opts.intercept, "weighted": prep.weights_train is not None},
    )

    if opts.coef_table:
        encoded_names: list[str] = prep.feature_schema["encoded_feature_names"]
        term_labels = (["(Intercept)"] if opts.intercept else []) + list(encoded_names)
        beta: np.ndarray = fit["beta"]
        se: np.ndarray = fit["se"]
        t_vals: np.ndarray = fit["t_vals"]
        p_vals: np.ndarray = fit["p_vals"]
        df_resid: int = fit["df_resid"]

        ci_level = coerce_ci_level(opts.coef_table_conf_int_level, 0.95)
        t_crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df_resid)) if df_resid > 0 else float("nan")

        cols = [
            jasp.TableColumn(key="term", label="", type="string"),
            jasp.TableColumn(key="estimate", label="Coefficient (\u03b2)", type="number"),
            jasp.TableColumn(key="se", label="Standard Error", type="number"),
            jasp.TableColumn(key="t", label="t", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
        if opts.coef_table_conf_int:
            ci_pct = f"{ci_level * 100.0:g}% Confidence Interval"
            cols.append(jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ci_pct))
            cols.append(jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ci_pct))

        rows: list[dict[str, Any]] = []
        for idx, lbl in enumerate(term_labels):
            b_i = _safe_float(beta[idx])
            se_i = _safe_float(se[idx])
            r: dict[str, Any] = {
                "term": lbl,
                "estimate": b_i,
                "se": se_i,
                "t": _safe_float(t_vals[idx]),
                "p": _safe_float(p_vals[idx]),
            }
            if opts.coef_table_conf_int:
                if b_i is not None and se_i is not None and np.isfinite(t_crit):
                    r["lower"] = _safe_float(b_i - t_crit * se_i)
                    r["upper"] = _safe_float(b_i + t_crit * se_i)
                else:
                    r["lower"] = None
                    r["upper"] = None
            rows.append(r)

        coef_footnotes = [
            "The regression coefficients for numeric features are standardized."
            if opts.scale_variables
            else "The regression coefficients are unstandardized."
        ]
        if opts.formula:
            inter_v = float(beta[0]) if opts.intercept else None
            slope_v = beta[1:] if opts.intercept else beta
            eq_str = _format_regression_equation(prep.target_name, encoded_names, slope_v, inter_v)
            coef_footnotes.append(f"Regression equation: {eq_str}")

        report.table(
            "coef_table",
            title="Regression Coefficients",
            columns=cols,
            rows=rows,
            footnotes=_make_footnotes(coef_footnotes, prefix="coef"),
        )

    return report


# ---------------------------------------------------------------------------
# 5. Neural Network Regression (`mlRegressionNeuralNetwork`)
# ---------------------------------------------------------------------------


class NeuralNetworkRegressionOptions(RegressionBaseOptions):
    """Options for Neural Network Regression (`mlRegressionNeuralNetwork.qml`)."""

    actfct: str = Field(default="sigmoid", alias="actfct")
    algorithm: str = Field(default="rprop+", alias="algorithm")
    learning_rate: float = Field(default=0.05, alias="learningRate")
    loss_function: str = Field(default="sumOfSquares", alias="lossFunction")
    threshold: float = Field(default=1.0, alias="threshold")
    max_training_repetitions: int = Field(default=100000, alias="maxTrainingRepetitions")

    layers: Any = Field(default_factory=lambda: [{"nodes": 1}], alias="layers")
    nodes: int = Field(default=1, alias="nodes")

    population_size: int = Field(default=20, alias="populationSize")
    max_generations: int = Field(default=10, alias="maxGenerations")
    max_layers: int = Field(default=10, alias="maxLayers")
    max_nodes: int = Field(default=10, alias="maxNodes")
    selection_method: str = Field(default="roulette", alias="selectionMethod")
    candidates: int = Field(default=5, alias="candidates")
    crossover_method: str = Field(default="uniform", alias="crossoverMethod")
    mutation_method: str = Field(default="random", alias="mutationMethod")
    mutation_rate: float = Field(default=10.0, alias="mutationRate")
    survival_method: str = Field(default="fitness", alias="survivalMethod")
    elitism: bool = Field(default=True, alias="elitism")
    elitism_proportion: float = Field(default=10.0, alias="elitismProportion")

    coefficients_table: bool = Field(default=False, alias="coefficientsTable")
    mean_squared_error_plot: bool = Field(default=False, alias="meanSquaredErrorPlot")
    activation_function_plot: bool = Field(default=False, alias="activationFunctionPlot")
    network_graph: bool = Field(default=False, alias="networkGraph")


_NN_ACT_INFO: dict[str, tuple[str, str]] = {
    "linear": ("identity", "Linear"),
    "binary": ("tanh", "Binary"),
    "sigmoid": ("logistic", "Logistic Sigmoid"),
    "sin": ("tanh", "Sine"),
    "cosin": ("tanh", "Cosine"),
    "arctan": ("tanh", "Inverse Tangent"),
    "tanh": ("tanh", "Hyperbolic Tangent"),
    "relu": ("relu", "ReLU"),
    "softplus": ("relu", "Softplus"),
    "softsign": ("tanh", "Softsign"),
    "elu": ("relu", "ELU"),
    "lrelu": ("relu", "Leaky ReLU"),
    "silu": ("relu", "SiLU"),
    "mish": ("relu", "Mish"),
    "gaussian": ("tanh", "Gaussian"),
    "gelu": ("relu", "GeLU"),
}

_EXACT_SKLEARN_ACTS = {"linear", "sigmoid", "tanh", "relu"}


def _eval_activation_curve(actfct: str, x: np.ndarray) -> np.ndarray:
    """Exact mathematical activation function curve for all 16 QML `actfct` choices."""
    xc = np.clip(x, -40.0, 40.0)
    if actfct == "linear":
        return x.copy()
    if actfct == "binary":
        return np.where(x < 0.0, 0.0, 1.0)
    if actfct == "sigmoid":
        return 1.0 / (1.0 + np.exp(-xc))
    if actfct == "sin":
        return np.sin(x)
    if actfct == "cosin":
        return np.cos(x)
    if actfct == "arctan":
        return np.arctan(x)
    if actfct == "tanh":
        return np.tanh(x)
    if actfct == "relu":
        return np.maximum(0.0, x)
    if actfct == "softplus":
        return np.log1p(np.exp(xc))
    if actfct == "softsign":
        return x / (np.abs(x) + 1.0)
    if actfct == "elu":
        return np.where(x <= 0.0, np.exp(xc) - 1.0, x)
    if actfct == "lrelu":
        return np.where(x < 0.0, 0.01 * x, x)
    if actfct == "silu":
        return x / (1.0 + np.exp(-xc))
    if actfct == "mish":
        return x * np.tanh(np.log1p(np.exp(xc)))
    if actfct == "gaussian":
        return np.exp(-(x * x))
    if actfct == "gelu":
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))
    return 1.0 / (1.0 + np.exp(-xc))


def _fit_single_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    hidden: tuple[int, ...],
    sk_act: str,
    algorithm: str,
    learning_rate: float,
    tol: float,
    max_iter: int,
    seed: int,
) -> MLPRegressor:
    use_adam = algorithm == "backprop" or X_tr.shape[0] > 600
    solver = "adam" if use_adam else "lbfgs"
    kwargs: dict[str, Any] = {
        "hidden_layer_sizes": hidden,
        "activation": sk_act,
        "solver": solver,
        "tol": tol,
        "max_iter": max_iter,
        "random_state": seed,
    }
    if use_adam:
        kwargs["learning_rate_init"] = float(np.clip(learning_rate, 1e-4, 0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        model = MLPRegressor(**kwargs).fit(X_tr, y_tr)
    return model


@jasp.step(cache="auto")
def _fit_neural_network_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    *,
    model_optimization: str,
    model_valid: str,
    no_of_folds: int,
    uses_validation_split: bool,
    actfct: str,
    algorithm: str,
    learning_rate: float,
    threshold: float,
    max_training_repetitions: int,
    manual_layers: tuple[int, ...],
    population_size: int,
    max_generations: int,
    max_layers: int,
    max_nodes: int,
    mutation_rate: float,
    elitism: bool,
    elitism_proportion: float,
    seed: int,
) -> dict[str, Any]:
    sk_act, act_label = _NN_ACT_INFO.get(actfct, ("logistic", "Logistic Sigmoid"))
    tol = float(np.clip(threshold * 1e-4, 1e-5, 1e-2))
    final_max_iter = max(50, min(int(max_training_repetitions), 350))
    search_max_iter = max(30, min(int(max_training_repetitions), 90))

    is_manual = model_optimization == "manual"
    gen_indices: list[int] = []
    gen_train_mse: list[float] = []
    gen_val_mse: list[float] = []
    valid_mse: float | None = None

    if is_manual:
        best_arch = tuple(max(1, min(64, int(n))) for n in (manual_layers or (1,)))
        model = _fit_single_mlp(
            X_train,
            y_train,
            hidden=best_arch,
            sk_act=sk_act,
            algorithm=algorithm,
            learning_rate=learning_rate,
            tol=tol,
            max_iter=final_max_iter,
            seed=seed,
        )
        loss_curve = [float(v) for v in getattr(model, "loss_curve_", []) if np.isfinite(v)]
    else:
        rng = np.random.default_rng(seed)
        n_gens = max(1, min(int(max_generations), 8))
        pop_n = max(4, min(int(population_size), 8))
        cap_layers = max(1, min(int(max_layers), 4))
        cap_nodes = max(1, min(int(max_nodes), 16))
        mut_p = float(np.clip(mutation_rate, 0.05, 0.95))
        elite_n = max(1, min(pop_n - 1, int(round(pop_n * elitism_proportion)))) if elitism else 1

        X_tr_eval = X_train if uses_validation_split else X_train_val
        y_tr_eval = y_train if uses_validation_split else y_train_val
        cv_splits = (
            None
            if uses_validation_split
            else make_cv_splits(
                X_train_val,
                y_train_val,
                task="regression",
                model_valid=model_valid,
                no_of_folds=min(3, max(2, int(no_of_folds))),
                seed=seed,
            )
        )

        def _random_arch() -> tuple[int, ...]:
            n_l = int(rng.integers(1, cap_layers + 1))
            return tuple(int(rng.integers(1, cap_nodes + 1)) for _ in range(n_l))

        # Seed initial population with sensible baselines + random topologies
        population: list[tuple[int, ...]] = [(min(4, cap_nodes),), (min(8, cap_nodes),)]
        while len(population) < pop_n:
            population.append(_random_arch())

        eval_cache: dict[tuple[int, ...], tuple[float, float]] = {}

        def _eval_arch(arch: tuple[int, ...]) -> tuple[float, float]:
            if arch in eval_cache:
                return eval_cache[arch]
            if uses_validation_split:
                m = _fit_single_mlp(
                    X_tr_eval,
                    y_tr_eval,
                    hidden=arch,
                    sk_act=sk_act,
                    algorithm=algorithm,
                    learning_rate=learning_rate,
                    tol=tol,
                    max_iter=search_max_iter,
                    seed=seed,
                )
                tr_e = _mse(y_tr_eval, m.predict(X_tr_eval))
                va_e = _mse(y_val, m.predict(X_val))
            else:
                assert cv_splits is not None
                f_tr, f_va = [], []
                for f_i, (tr_i, va_i) in enumerate(cv_splits):
                    m = _fit_single_mlp(
                        X_train_val[tr_i],
                        y_train_val[tr_i],
                        hidden=arch,
                        sk_act=sk_act,
                        algorithm=algorithm,
                        learning_rate=learning_rate,
                        tol=tol,
                        max_iter=search_max_iter,
                        seed=seed + f_i,
                    )
                    f_tr.append(_mse(y_train_val[tr_i], m.predict(X_train_val[tr_i])))
                    f_va.append(_mse(y_train_val[va_i], m.predict(X_train_val[va_i])))
                tr_e = float(np.mean(f_tr))
                va_e = float(np.mean(f_va))
            if not np.isfinite(va_e):
                va_e = 1e18
            if not np.isfinite(tr_e):
                tr_e = 1e18
            eval_cache[arch] = (va_e, tr_e)
            return va_e, tr_e

        best_arch = population[0]
        best_val = float("inf")

        with jasp.progress("Optimizing neural network topology", total=n_gens) as pb:
            for gen in range(1, n_gens + 1):
                jasp.check_cancelled()
                scored: list[tuple[float, float, tuple[int, ...]]] = []
                for arch in population:
                    jasp.check_cancelled()
                    va_e, tr_e = _eval_arch(arch)
                    scored.append((va_e, tr_e, arch))
                scored.sort(key=lambda t: t[0])
                if scored[0][0] < best_val:
                    best_val = scored[0][0]
                    best_arch = scored[0][2]

                gen_indices.append(gen)
                gen_val_mse.append(float(scored[0][0]))
                gen_train_mse.append(float(scored[0][1]))
                pb.advance(1)

                if gen == n_gens:
                    break

                # Next generation: elites + crossover & mutation offspring
                elites = [t[2] for t in scored[:elite_n]]
                next_pop = list(elites)
                pool = [t[2] for t in scored[: max(2, pop_n // 2)]]
                while len(next_pop) < pop_n:
                    p1 = pool[int(rng.integers(0, len(pool)))]
                    p2 = pool[int(rng.integers(0, len(pool)))]
                    cut1 = max(1, (len(p1) + 1) // 2)
                    cut2 = len(p2) // 2
                    child_list = list(p1[:cut1] + p2[cut2:])[:cap_layers] or [1]
                    if float(rng.random()) < mut_p:
                        pos = int(rng.integers(0, len(child_list)))
                        child_list[pos] = int(rng.integers(1, cap_nodes + 1))
                    next_pop.append(tuple(child_list))
                population = next_pop

        model = _fit_single_mlp(
            X_tr_eval,
            y_tr_eval,
            hidden=best_arch,
            sk_act=sk_act,
            algorithm=algorithm,
            learning_rate=learning_rate,
            tol=tol,
            max_iter=final_max_iter,
            seed=seed,
        )
        valid_mse = _mse(y_val, model.predict(X_val)) if uses_validation_split else float(best_val)
        loss_curve = [float(v) for v in getattr(model, "loss_curve_", []) if np.isfinite(v)]

    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel()

    return {
        "estimator": model,
        "structure": list(best_arch),
        "n_layers": len(best_arch),
        "n_nodes": int(sum(best_arch)),
        "actfct": actfct,
        "sk_act": sk_act,
        "act_label": act_label,
        "valid_mse": _safe_float(valid_mse),
        "test_pred": test_pred,
        "all_pred": all_pred,
        "gen_indices": gen_indices,
        "gen_train_mse": gen_train_mse,
        "gen_val_mse": gen_val_mse,
        "loss_curve": loss_curve,
    }


def _nn_summary_columns(is_manual: bool) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="layers", label="Hidden Layers", type="int"),
        jasp.TableColumn(key="nodes", label="Nodes", type="int"),
        jasp.TableColumn(key="n_train", label="n(Train)", type="int"),
    ]
    if not is_manual:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="valid_mse", label="Validation MSE", type="number"))
    cols.append(jasp.TableColumn(key="test_mse", label="Test MSE", type="number"))
    return cols


def _extract_nn_weights_rows(
    model: MLPRegressor,
    input_names: list[str],
    output_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n_weight_mats = len(model.coefs_)

    for l_idx, (W, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        src_layer = "Input" if l_idx == 0 else f"Hidden {l_idx}"
        dst_layer = "Output" if l_idx == n_weight_mats - 1 else f"Hidden {l_idx + 1}"
        layer_str = f"{src_layer} \u2192 {dst_layer}"

        n_in, n_out = W.shape
        dst_names = (
            [output_name] if l_idx == n_weight_mats - 1 else [f"Hidden {l_idx + 1}.{j + 1}" for j in range(n_out)]
        )
        src_names = (
            [input_names[i] if i < len(input_names) else f"X{i + 1}" for i in range(n_in)]
            if l_idx == 0
            else [f"Hidden {l_idx}.{i + 1}" for i in range(n_in)]
        )

        # Bias / intercept weights into destination nodes
        for j in range(n_out):
            rows.append(
                {
                    "layer": layer_str,
                    "from_node": "Intercept",
                    "to_node": dst_names[j],
                    "weight": _safe_float(b[j]),
                }
            )
        # Connection weights
        for i in range(n_in):
            for j in range(n_out):
                rows.append(
                    {
                        "layer": layer_str,
                        "from_node": src_names[i],
                        "to_node": dst_names[j],
                        "weight": _safe_float(W[i, j]),
                    }
                )
    return rows


@jasp.analysis("mlRegressionNeuralNetwork")
def ml_regression_neural_network(data: jasp.Dataset, opts: NeuralNetworkRegressionOptions) -> jasp.Report:
    """Feedforward Neural Network Regression."""
    title = "Model Summary: Neural Network Regression"
    is_manual = opts.model_optimization == "manual"
    summary_cols = _nn_summary_columns(is_manual)

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        uses_validation_split=not is_manual,
    )
    if err is not None:
        return err
    assert prep is not None

    manual_layers = tuple(coerce_layers(opts.layers))
    mut_rate = coerce_percent_fraction(opts.mutation_rate, 0.10)
    elite_prop = coerce_percent_fraction(opts.elitism_proportion, 0.10)
    seed = effective_seed(opts.set_seed, opts.seed)

    fit = _fit_neural_network_step(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        model_optimization=opts.model_optimization,
        model_valid=opts.model_valid,
        no_of_folds=opts.no_of_folds,
        uses_validation_split=prep.uses_validation_split,
        actfct=opts.actfct,
        algorithm=opts.algorithm,
        learning_rate=opts.learning_rate,
        threshold=opts.threshold,
        max_training_repetitions=opts.max_training_repetitions,
        manual_layers=manual_layers,
        population_size=opts.population_size,
        max_generations=opts.max_generations,
        max_layers=opts.max_layers,
        max_nodes=opts.max_nodes,
        mutation_rate=mut_rate,
        elitism=opts.elitism,
        elitism_proportion=elite_prop,
        seed=seed,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))
    n_tr_d, n_va_d, n_te_d = _display_split_sizes(
        prep, is_manual=is_manual, model_valid=opts.model_valid, no_of_folds=opts.no_of_folds
    )

    row: dict[str, Any] = {
        "layers": fit["n_layers"],
        "nodes": fit["n_nodes"],
        "n_train": n_tr_d,
        "n_test": n_te_d,
        "test_mse": test_mse,
    }
    if not is_manual:
        row["n_valid"] = n_va_d
        row["valid_mse"] = fit["valid_mse"]

    footnotes: list[str] = list(prep.warnings)
    arch_str = ", ".join(str(n) for n in fit["structure"])
    footnotes.append(f"Hidden layer architecture: ({arch_str}).")
    if not is_manual:
        footnotes.append("The network topology is optimized with respect to the validation set mean squared error.")
    if opts.actfct not in _EXACT_SKLEARN_ACTS:
        footnotes.append(
            f"Activation function '{fit['act_label']}' is approximated using scikit-learn's '{fit['sk_act']}' activation during MLP training."
        )

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="Neural Network Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={
            "hidden_layers": fit["structure"],
            "activation": fit["sk_act"],
        },
    )

    encoded_names: list[str] = prep.feature_schema["encoded_feature_names"]

    if opts.coefficients_table:
        weight_rows = _extract_nn_weights_rows(fit["estimator"], encoded_names, prep.target_name)
        report.table(
            "network_weights",
            title="Network Weights",
            columns=[
                jasp.TableColumn(key="layer", label="Layer", type="string"),
                jasp.TableColumn(key="from_node", label="From", type="string"),
                jasp.TableColumn(key="to_node", label="To", type="string"),
                jasp.TableColumn(key="weight", label="Weight", type="number"),
            ],
            rows=weight_rows,
            footnotes=_make_footnotes(
                [f"The weights are inputs for the {fit['act_label']} activation function."],
                prefix="nn_w",
            ),
        )

    if opts.mean_squared_error_plot:
        if not is_manual and fit["gen_indices"]:
            val_lbl = "Validation set" if prep.uses_validation_split else "Cross-validation"
            chart = plot_line_curve(
                {
                    val_lbl: (fit["gen_indices"], fit["gen_val_mse"]),
                    "Training set": (fit["gen_indices"], fit["gen_train_mse"]),
                },
                x_title="Generation",
                y_title="Mean Squared Error",
                legend_title="Set",
                show_legend=True,
                show_points=True,
            )
            report.plot("mse_plot", "Mean Squared Error Plot", chart)
        elif fit["loss_curve"]:
            xs = list(range(1, len(fit["loss_curve"]) + 1))
            chart = plot_line_curve(
                {"Training loss": (xs, fit["loss_curve"])},
                x_title="Iteration",
                y_title="Training Loss",
                show_legend=False,
            )
            report.plot("mse_plot", "Training Loss Plot", chart)

    if opts.activation_function_plot:
        x_grid = np.linspace(-6.0, 6.0, 161)
        y_grid = _eval_activation_curve(opts.actfct, x_grid)
        chart = plot_line_curve(
            {fit["act_label"]: (x_grid, y_grid)},
            x_title="Input",
            y_title="Output",
            show_legend=False,
        )
        report.plot("activation_function", f"{fit['act_label']} Activation Function", chart)

    if opts.network_graph:
        chart = plot_neural_network(fit["estimator"].coefs_, encoded_names, [prep.target_name])
        report.plot("network_graph", "Network Structure Plot", chart)

    return report


# ---------------------------------------------------------------------------
# 6. Random Forest Regression (`mlRegressionRandomForest`)
# ---------------------------------------------------------------------------


class RandomForestRegressionOptions(RegressionBaseOptions):
    """Options for Random Forest Regression (`mlRegressionRandomForest.qml`)."""

    bagging_fraction: float = Field(default=50.0, alias="baggingFraction")
    no_of_predictors: str = Field(default="auto", alias="noOfPredictors")
    number_of_predictors: int = Field(default=1, alias="numberOfPredictors")
    no_of_trees: int = Field(default=100, alias="noOfTrees")
    max_trees: int = Field(default=100, alias="maxTrees")

    trees_vs_model_error_plot: bool = Field(default=False, alias="treesVsModelErrorPlot")
    accuracy_decrease_plot: bool = Field(default=False, alias="accuracyDecreasePlot")
    purity_increase_plot: bool = Field(default=False, alias="purityIncreasePlot")


def _rf_tree_checkpoints(n_max: int) -> list[int]:
    if n_max <= 15:
        return list(range(1, n_max + 1))
    pts = np.unique(np.round(np.linspace(1, n_max, 25)).astype(int)).tolist()
    if n_max not in pts:
        pts.append(n_max)
    return [int(p) for p in pts if p >= 1]


def _rf_oob_mse(model: RandomForestRegressor, y_train: np.ndarray) -> float | None:
    oob_pred = getattr(model, "oob_prediction_", None)
    if oob_pred is None:
        return None
    pred = np.asarray(oob_pred, dtype=np.float64).ravel()
    valid = np.isfinite(pred) & np.isfinite(y_train)
    if not np.any(valid):
        return None
    return _safe_float(_mse(y_train[valid], pred[valid]))


@jasp.step(cache="auto")
def _fit_random_forest_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    col_groups: tuple[tuple[int, ...], ...],
    *,
    model_optimization: str,
    uses_validation_split: bool,
    no_of_trees: int,
    max_trees: int,
    no_of_predictors: str,
    number_of_predictors: int,
    bagging_fraction: float,
    seed: int,
) -> dict[str, Any]:
    is_manual = model_optimization == "manual"
    X_fit = X_train if (is_manual or uses_validation_split) else X_train_val
    y_fit = y_train if (is_manual or uses_validation_split) else y_train_val

    n_fit, p_enc = X_fit.shape
    if no_of_predictors == "manual" and int(number_of_predictors) >= 1:
        max_feat = max(1, min(int(number_of_predictors), p_enc))
    else:
        max_feat = max(1, int(np.floor(np.sqrt(p_enc))))

    frac = float(np.clip(bagging_fraction, 0.1, 0.99))
    max_samples: float | None = frac if int(round(frac * n_fit)) >= 2 else None
    use_oob = n_fit >= 5

    n_target_trees = max(1, min(2000, int(no_of_trees if is_manual else max_trees)))
    checkpoints = _rf_tree_checkpoints(n_target_trees)

    # Scale extreme targets inside sklearn RF to prevent int64 cast warnings / criterion overflow
    y_abs_max = float(np.max(np.abs(y_fit))) if y_fit.size > 0 else 0.0
    if math.isfinite(y_abs_max) and (y_abs_max > 1e15 or (0.0 < y_abs_max < 1e-15)):
        y_scale = y_abs_max
    else:
        y_scale = 1.0
    y_fit_s = y_fit / y_scale
    y_val_s = y_val / y_scale
    y_scale2 = y_scale * y_scale

    sweep_rf = RandomForestRegressor(
        n_estimators=checkpoints[0],
        max_features=max_feat,
        max_samples=max_samples,
        bootstrap=True,
        oob_score=use_oob,
        warm_start=True,
        random_state=seed,
    )

    tree_grid: list[int] = []
    oob_curve: list[float] = []
    val_curve: list[float] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for n_t in checkpoints:
            jasp.check_cancelled()
            sweep_rf.set_params(n_estimators=n_t)
            sweep_rf.fit(X_fit, y_fit_s)
            tree_grid.append(n_t)
            oob_v = _rf_oob_mse(sweep_rf, y_fit_s)
            if oob_v is None:
                oob_v = _mse(y_fit_s, sweep_rf.predict(X_fit))
            oob_curve.append(float(oob_v) * y_scale2)
            if uses_validation_split and X_val.shape[0] > 0:
                val_curve.append(_mse(y_val_s, sweep_rf.predict(X_val)) * y_scale2)

    if is_manual:
        best_trees = n_target_trees
        model = sweep_rf
        valid_mse: float | None = None
    else:
        if uses_validation_split and val_curve:
            best_idx = int(np.argmin(val_curve))
            best_trees = tree_grid[best_idx]
        else:
            best_idx = int(np.argmin(oob_curve))
            best_trees = tree_grid[best_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = RandomForestRegressor(
                n_estimators=best_trees,
                max_features=max_feat,
                max_samples=max_samples,
                bootstrap=True,
                oob_score=use_oob,
                random_state=seed,
            ).fit(X_fit, y_fit_s)
        valid_mse = _mse(y_val_s, model.predict(X_val)) * y_scale2 if uses_validation_split else float(oob_curve[best_idx])

    oob_raw = _rf_oob_mse(model, y_fit_s)
    oob_error = float(oob_raw) * y_scale2 if oob_raw is not None else None
    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel() * y_scale
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel() * y_scale

    # Impurity-based node purity importance (scaled to total RSS reduction per tree)
    total_sse = float(np.sum((y_fit_s - float(np.mean(y_fit_s))) ** 2)) * y_scale2
    enc_purity = np.asarray(model.feature_importances_, dtype=np.float64).ravel() * max(total_sse, 1.0)

    # Permutation MSE increase (Mean Decrease in Accuracy) per raw feature group
    X_perm_eval = X_val if (uses_validation_split and X_val.shape[0] >= 4) else X_fit
    y_perm_eval = y_val_s if (uses_validation_split and X_val.shape[0] >= 4) else y_fit_s
    base_mse = _mse(y_perm_eval, model.predict(X_perm_eval)) * y_scale2
    rng = np.random.default_rng(seed + 17)
    n_rep = 8
    acc_decrease: list[float] = []
    for grp in col_groups:
        jasp.check_cancelled()
        deltas: list[float] = []
        for _ in range(n_rep):
            X_p = X_perm_eval.copy()
            perm = rng.permutation(X_p.shape[0])
            for c_i in grp:
                if 0 <= c_i < X_p.shape[1]:
                    X_p[:, c_i] = X_p[perm, c_i]
            deltas.append(_mse(y_perm_eval, model.predict(X_p)) * y_scale2 - base_mse)
        acc_decrease.append(float(np.mean(deltas)))

    return {
        "estimator": model,
        "best_trees": int(best_trees),
        "max_features": int(max_feat),
        "valid_mse": _safe_float(valid_mse),
        "oob_error": _safe_float(oob_error),
        "test_pred": test_pred,
        "all_pred": all_pred,
        "tree_grid": tree_grid,
        "oob_curve": oob_curve,
        "val_curve": val_curve,
        "enc_purity": enc_purity,
        "acc_decrease": acc_decrease,
    }


def _rf_summary_columns(is_manual: bool) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="trees", label="Trees", type="int"),
        jasp.TableColumn(key="preds", label="Features per split", type="int"),
        jasp.TableColumn(key="n_train", label="n(Train)", type="int"),
    ]
    if not is_manual:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="valid_mse", label="Validation MSE", type="number"))
    cols.append(jasp.TableColumn(key="test_mse", label="Test MSE", type="number"))
    cols.append(jasp.TableColumn(key="oob", label="OOB Error", type="number"))
    return cols


@jasp.analysis("mlRegressionRandomForest")
def ml_regression_random_forest(data: jasp.Dataset, opts: RandomForestRegressionOptions) -> jasp.Report:
    """Random Forest Regression."""
    title = "Model Summary: Random Forest Regression"
    is_manual = opts.model_optimization == "manual"
    summary_cols = _rf_summary_columns(is_manual)

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        uses_validation_split=not is_manual,
    )
    if err is not None:
        return err
    assert prep is not None

    bag_frac = coerce_percent_fraction(opts.bagging_fraction, 0.50)
    seed = effective_seed(opts.set_seed, opts.seed)
    col_groups_tuple = tuple(tuple(g) for g in prep.feature_schema["feature_col_groups"])

    fit = _fit_random_forest_step(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        col_groups_tuple,
        model_optimization=opts.model_optimization,
        uses_validation_split=prep.uses_validation_split,
        no_of_trees=opts.no_of_trees,
        max_trees=opts.max_trees,
        no_of_predictors=opts.no_of_predictors,
        number_of_predictors=opts.number_of_predictors,
        bagging_fraction=bag_frac,
        seed=seed,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))
    n_tr_d, n_va_d, n_te_d = _display_split_sizes(
        prep, is_manual=is_manual, model_valid=opts.model_valid, no_of_folds=opts.no_of_folds
    )

    row: dict[str, Any] = {
        "trees": fit["best_trees"],
        "preds": fit["max_features"],
        "n_train": n_tr_d,
        "n_test": n_te_d,
        "test_mse": test_mse,
        "oob": fit["oob_error"],
    }
    if not is_manual:
        row["n_valid"] = n_va_d
        row["valid_mse"] = fit["valid_mse"]

    footnotes: list[str] = list(prep.warnings)
    if not is_manual:
        criterion = "validation set mean squared error" if prep.uses_validation_split else "out-of-bag mean squared error"
        footnotes.append(f"The model is optimized with respect to the {criterion}.")

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="Random Forest Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={
            "trees": fit["best_trees"],
            "max_features": fit["max_features"],
        },
    )

    if opts.trees_vs_model_error_plot and fit["tree_grid"]:
        series: dict[str, tuple[list[int], list[float]]] = {
            "Out-of-bag": (fit["tree_grid"], fit["oob_curve"]),
        }
        if not is_manual and fit["val_curve"]:
            series["Validation set"] = (fit["tree_grid"], fit["val_curve"])
        chart = plot_line_curve(
            series,  # type: ignore[arg-type]
            x_title="Number of Trees",
            y_title="Mean Squared Error",
            legend_title="Error Type",
            show_legend=len(series) > 1,
            show_points=len(fit["tree_grid"]) <= 15,
            optimal_x=float(fit["best_trees"]) if not is_manual else None,
            optimal_label=f"Optimal = {fit['best_trees']}",
        )
        report.plot("trees_vs_error", "Out-of-bag Mean Squared Error Plot", chart)

    if opts.accuracy_decrease_plot:
        chart = plot_bar_importance(
            prep.predictor_names,
            fit["acc_decrease"],
            x_title="Mean Decrease in Accuracy (MSE Increase)",
        )
        report.plot("accuracy_decrease", "Mean Decrease in Accuracy", chart)

    if opts.purity_increase_plot:
        purity_pairs = _aggregate_encoded_importances(
            fit["enc_purity"],
            prep.predictor_names,
            prep.feature_schema["feature_col_groups"],
            normalize_pct=False,
        )
        chart = plot_bar_importance(
            [p[0] for p in purity_pairs],
            [p[1] for p in purity_pairs],
            x_title="Total Increase in Node Purity",
        )
        report.plot("purity_increase", "Total Increase in Node Purity", chart)

    return report


# ---------------------------------------------------------------------------
# 7. Regularized Linear Regression (`mlRegressionRegularized`)
# ---------------------------------------------------------------------------


class RegularizedRegressionOptions(RegressionBaseOptions):
    """Options for Regularized Linear Regression (`mlRegressionRegularized.qml`)."""

    model_optimization: str = Field(default="optMin", alias="modelOptimization")
    opt_min: bool = Field(default=True, alias="optMin")
    opt_1se: bool = Field(default=False, alias="opt1SE")

    weights: str = Field(default="", alias="weights")
    intercept: bool = Field(default=True, alias="intercept")
    penalty: str = Field(default="lasso", alias="penalty")
    alpha: float = Field(default=0.5, alias="alpha")
    convergence_threshold: float = Field(default=1e-7, alias="convergenceThreshold")
    lambda_val: float = Field(default=1.0, alias="lambda")

    coef_table: bool = Field(default=False, alias="coefTable")
    coef_table_conf_int: bool = Field(default=False, alias="coefTableConfInt")
    coef_table_conf_int_level: float = Field(default=95.0, alias="coefTableConfIntLevel")
    formula: bool = Field(default=False, alias="formula")

    variable_trace: bool = Field(default=False, alias="variableTrace")
    variable_trace_legend: bool = Field(default=True, alias="variableTraceLegend")
    lambda_evaluation: bool = Field(default=False, alias="lambdaEvaluation")
    lambda_evaluation_legend: bool = Field(default=True, alias="lambdaEvaluationLegend")


_PENALTY_LABELS: dict[str, str] = {
    "lasso": "L1 (Lasso)",
    "ridge": "L2 (Ridge)",
    "elasticNet": "Elastic Net",
}


def _fit_regularized_estimator(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None,
    *,
    penalty: str,
    l1_ratio: float,
    lam: float,
    intercept: bool,
    tol: float,
) -> LinearRegression | Ridge | Lasso | ElasticNet:
    if lam <= 1e-12:
        est: LinearRegression | Ridge | Lasso | ElasticNet = LinearRegression(fit_intercept=intercept)
    elif penalty == "ridge" or (penalty == "elasticNet" and l1_ratio <= 1e-9):
        est = Ridge(alpha=float(lam), fit_intercept=intercept, tol=tol)
    elif penalty == "lasso" or (penalty == "elasticNet" and l1_ratio >= 1.0 - 1e-9):
        est = Lasso(alpha=float(lam), fit_intercept=intercept, tol=tol, max_iter=3000)
    else:
        est = ElasticNet(
            alpha=float(lam),
            l1_ratio=float(l1_ratio),
            fit_intercept=intercept,
            tol=tol,
            max_iter=3000,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        if sample_weight is not None:
            est.fit(X, y, sample_weight=sample_weight)
        else:
            est.fit(X, y)
    return est


@jasp.step(cache="auto")
def _fit_regularized_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    weights_train: np.ndarray | None,
    weights_train_val: np.ndarray | None,
    *,
    model_optimization: str,
    uses_validation_split: bool,
    penalty: str,
    alpha: float,
    manual_lambda: float,
    intercept: bool,
    convergence_threshold: float,
    no_of_folds: int,
    seed: int,
) -> dict[str, Any]:
    is_manual = model_optimization == "manual"
    X_fit = X_train if (is_manual or uses_validation_split) else X_train_val
    y_fit = y_train if (is_manual or uses_validation_split) else y_train_val
    w_fit = weights_train if (is_manual or uses_validation_split) else weights_train_val

    pen = penalty if penalty in _PENALTY_LABELS else "lasso"
    if pen == "ridge":
        l1_ratio = 0.0
    elif pen == "lasso":
        l1_ratio = 1.0
    else:
        l1_ratio = float(np.clip(alpha, 0.0, 1.0))

    tol = float(np.clip(convergence_threshold, 1e-7, 1e-2))

    # Build data-adaptive log-spaced lambda grid (descending like glmnet)
    n_fit = int(X_fit.shape[0])
    X_c = X_fit - np.mean(X_fit, axis=0, keepdims=True) if intercept else X_fit
    y_c = y_fit - float(np.mean(y_fit)) if intercept else y_fit
    max_corr = float(np.max(np.abs(X_c.T @ y_c))) / max(1, n_fit) if X_c.size else 1.0
    if pen == "ridge" or l1_ratio <= 1e-9:
        lam_max = max(max_corr * 10.0, 10.0)
    else:
        lam_max = max(max_corr / max(l1_ratio, 0.05), 0.1)
    lam_min_grid = max(lam_max * 1e-4, 1e-5)
    lambdas = np.geomspace(lam_max, lam_min_grid, 35)

    # Internal CV on training set for lambda evaluation curve, optMin, and opt1SE
    n_folds = min(10 if pen == "ridge" else 5, max(2, n_fit // 2))
    if not uses_validation_split and not is_manual:
        n_folds = max(2, min(int(no_of_folds), n_fit))
    cv_splits = make_cv_splits(
        X_fit,
        y_fit,
        task="regression",
        model_valid="validationKFold",
        no_of_folds=n_folds,
        seed=seed,
    )

    cv_mse = np.empty(lambdas.size, dtype=np.float64)
    cv_se = np.empty(lambdas.size, dtype=np.float64)
    coef_path = np.empty((lambdas.size, X_fit.shape[1]), dtype=np.float64)

    for i, lam in enumerate(lambdas):
        jasp.check_cancelled()
        fold_mses = np.empty(len(cv_splits), dtype=np.float64)
        for f_i, (tr_i, va_i) in enumerate(cv_splits):
            w_sub = w_fit[tr_i] if w_fit is not None else None
            m_f = _fit_regularized_estimator(
                X_fit[tr_i],
                y_fit[tr_i],
                w_sub,
                penalty=pen,
                l1_ratio=l1_ratio,
                lam=float(lam),
                intercept=intercept,
                tol=tol,
            )
            fold_mses[f_i] = _mse(y_fit[va_i], m_f.predict(X_fit[va_i]))
        cv_mse[i] = float(np.mean(fold_mses))
        if fold_mses.size > 1:
            fm_scale = float(np.max(np.abs(fold_mses)))
            fm_std = fm_scale * float(np.std(fold_mses / fm_scale, ddof=1)) if (fm_scale > 0.0 and math.isfinite(fm_scale)) else 0.0
            cv_se[i] = fm_std / math.sqrt(fold_mses.size)
        else:
            cv_se[i] = 0.0

        m_full = _fit_regularized_estimator(
            X_fit,
            y_fit,
            w_fit,
            penalty=pen,
            l1_ratio=l1_ratio,
            lam=float(lam),
            intercept=intercept,
            tol=tol,
        )
        coef_path[i, :] = np.asarray(m_full.coef_, dtype=np.float64).ravel()

    min_idx = int(np.argmin(cv_mse))
    lambda_min = float(lambdas[min_idx])
    thresh_1se = float(cv_mse[min_idx] + cv_se[min_idx])
    eligible = np.flatnonzero(cv_mse <= thresh_1se)
    lambda_1se = float(np.max(lambdas[eligible])) if eligible.size > 0 else lambda_min

    if model_optimization == "manual":
        selected_lambda = max(0.0, float(manual_lambda))
    elif model_optimization == "opt1SE":
        selected_lambda = lambda_1se
    else:
        selected_lambda = lambda_min

    model = _fit_regularized_estimator(
        X_fit,
        y_fit,
        w_fit,
        penalty=pen,
        l1_ratio=l1_ratio,
        lam=selected_lambda,
        intercept=intercept,
        tol=tol,
    )

    if is_manual:
        valid_mse: float | None = None
    elif uses_validation_split and X_val.shape[0] > 0:
        valid_mse = _mse(y_val, model.predict(X_val))
    else:
        sel_idx = int(np.argmin(np.abs(lambdas - selected_lambda)))
        valid_mse = float(cv_mse[sel_idx])

    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel()

    return {
        "estimator": model,
        "penalty": pen,
        "penalty_label": _PENALTY_LABELS[pen],
        "l1_ratio": float(l1_ratio),
        "selected_lambda": float(selected_lambda),
        "lambda_min": lambda_min,
        "lambda_1se": lambda_1se,
        "valid_mse": _safe_float(valid_mse),
        "test_pred": test_pred,
        "all_pred": all_pred,
        "lambdas": lambdas.tolist(),
        "cv_mse": cv_mse.tolist(),
        "cv_se": cv_se.tolist(),
        "coef_path": coef_path,
        "coefs": np.asarray(model.coef_, dtype=np.float64).ravel(),
        "intercept_val": float(model.intercept_) if intercept else None,
    }


def _plot_lambda_evaluation(
    lambdas: list[float],
    cv_mse: list[float],
    cv_se: list[float],
    *,
    lambda_min: float,
    lambda_1se: float,
    show_legend: bool,
) -> alt.LayerChart:
    """Cross-validated MSE ± 1 SE vs log(lambda) with optMin and opt1SE reference lines."""
    log_lams = [float(np.log(max(l, 1e-12))) for l in lambdas]
    rows = [
        {
            "log_lambda": ll,
            "lambda": float(l),
            "mse": float(m),
            "lo": float(max(0.0, m - s)),
            "hi": float(m + s),
            "order": i,
        }
        for i, (ll, l, m, s) in enumerate(zip(log_lams, lambdas, cv_mse, cv_se))
        if np.isfinite(ll) and np.isfinite(m) and np.isfinite(s)
    ]
    df = pl.DataFrame(rows)

    ribbon = (
        alt.Chart(df)
        .mark_area(opacity=0.22, clip=True)
        .encode(
            x=alt.X("log_lambda:Q", title="log(\u03bb)", scale=alt.Scale(zero=False)),
            y=alt.Y("lo:Q", title="Cross-Validated Mean Squared Error", scale=alt.Scale(zero=False)),
            y2=alt.Y2("hi:Q"),
        )
    )
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("log_lambda:Q", title="log(\u03bb)", scale=alt.Scale(zero=False)),
            y=alt.Y("mse:Q", title="Cross-Validated Mean Squared Error", scale=alt.Scale(zero=False)),
            order=alt.Order("order:Q"),
            tooltip=[
                alt.Tooltip("lambda:Q", title="\u03bb", format=".4g"),
                alt.Tooltip("log_lambda:Q", title="log(\u03bb)", format=".3f"),
                alt.Tooltip("mse:Q", title="CV MSE", format=".4f"),
            ],
        )
    )
    marker_df = pl.DataFrame(
        {
            "x": [float(np.log(max(lambda_min, 1e-12))), float(np.log(max(lambda_1se, 1e-12)))],
            "Criterion": ["Min. CV MSE (\u03bb min)", "\u03bb 1 SE"],
            "lambda_val": [float(lambda_min), float(lambda_1se)],
        }
    )
    rules = (
        alt.Chart(marker_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.6, clip=True)
        .encode(
            x=alt.X("x:Q", title="log(\u03bb)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Criterion:N",
                sort=["Min. CV MSE (\u03bb min)", "\u03bb 1 SE"],
                legend=alt.Legend(title="Selection") if show_legend else None,
            ),
            tooltip=[
                alt.Tooltip("Criterion:N"),
                alt.Tooltip("lambda_val:Q", title="\u03bb", format=".4g"),
            ],
        )
    )
    return (
        alt.layer(ribbon, line, rules)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=460, height=300)
    )


def _regularized_summary_columns(is_manual: bool, is_elastic: bool) -> list[jasp.TableColumn]:
    cols = [jasp.TableColumn(key="penalty", label="Penalty", type="string")]
    if is_elastic:
        cols.append(jasp.TableColumn(key="alpha", label="\u03b1", type="number"))
    cols.append(jasp.TableColumn(key="lambda_val", label="\u03bb", type="number"))
    cols.append(jasp.TableColumn(key="n_train", label="n(Train)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="valid_mse", label="Validation MSE", type="number"))
    cols.append(jasp.TableColumn(key="test_mse", label="Test MSE", type="number"))
    return cols


@jasp.analysis("mlRegressionRegularized")
def ml_regression_regularized(data: jasp.Dataset, opts: RegularizedRegressionOptions) -> jasp.Report:
    """Regularized Linear Regression (Lasso, Ridge, Elastic Net)."""
    title = "Model Summary: Regularized Linear Regression"
    is_manual = opts.model_optimization == "manual"
    is_elastic = opts.penalty == "elasticNet"
    summary_cols = _regularized_summary_columns(is_manual, is_elastic)

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        weight_col=opts.weights,
        uses_validation_split=not is_manual,
        drop_first=False,
        numeric_predictors_only=True,
    )
    if err is not None:
        return err
    assert prep is not None

    seed = effective_seed(opts.set_seed, opts.seed)
    fit = _fit_regularized_step(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        prep.weights_train,
        prep.weights_train_val,
        model_optimization=opts.model_optimization,
        uses_validation_split=prep.uses_validation_split,
        penalty=opts.penalty,
        alpha=opts.alpha,
        manual_lambda=opts.lambda_val,
        intercept=opts.intercept,
        convergence_threshold=opts.convergence_threshold,
        no_of_folds=opts.no_of_folds,
        seed=seed,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))
    n_tr_d, n_va_d, n_te_d = _display_split_sizes(
        prep, is_manual=is_manual, model_valid=opts.model_valid, no_of_folds=opts.no_of_folds
    )

    row: dict[str, Any] = {
        "penalty": fit["penalty_label"],
        "lambda_val": _safe_float(fit["selected_lambda"]),
        "n_train": n_tr_d,
        "n_test": n_te_d,
        "test_mse": test_mse,
    }
    if is_elastic:
        row["alpha"] = _safe_float(fit["l1_ratio"])
    if not is_manual:
        row["n_valid"] = n_va_d
        row["valid_mse"] = fit["valid_mse"]

    footnotes: list[str] = list(prep.warnings)
    if opts.model_optimization == "optMin":
        footnotes.append("The penalty parameter \u03bb is selected to minimize cross-validated mean squared error.")
    elif opts.model_optimization == "opt1SE":
        footnotes.append("The penalty parameter \u03bb is selected as the largest value within 1 SE of the minimum CV MSE.")
    if fit["selected_lambda"] <= 1e-12:
        footnotes.append("When \u03bb is set to 0, ordinary linear regression is performed.")

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="Regularized Linear Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={
            "penalty": fit["penalty_label"],
            "alpha": fit["l1_ratio"],
            "lambda": fit["selected_lambda"],
        },
    )

    encoded_names: list[str] = prep.feature_schema["encoded_feature_names"]

    if opts.coef_table:
        rows: list[dict[str, Any]] = []
        if opts.intercept:
            rows.append({"term": "(Intercept)", "estimate": _safe_float(fit["intercept_val"])})
        for name, val in zip(encoded_names, fit["coefs"]):
            rows.append({"term": name, "estimate": _safe_float(val)})
        coef_footnotes = [
            "The regression coefficients are standardized."
            if opts.scale_variables
            else "The regression coefficients are unstandardized."
        ]
        if opts.formula:
            eq_str = _format_regression_equation(
                prep.target_name, encoded_names, fit["coefs"], fit["intercept_val"]
            )
            coef_footnotes.append(f"Regression equation: {eq_str}")
        report.table(
            "coef_table",
            title="Regression Coefficients",
            columns=[
                jasp.TableColumn(key="term", label="", type="string"),
                jasp.TableColumn(key="estimate", label="Coefficient (\u03b2)", type="number"),
            ],
            rows=rows,
            footnotes=_make_footnotes(coef_footnotes, prefix="coef"),
        )

    if opts.variable_trace:
        log_lams = [float(np.log(max(l, 1e-12))) for l in fit["lambdas"]]
        coef_mat: np.ndarray = fit["coef_path"]
        series_map = {
            fname: (log_lams, coef_mat[:, j].tolist())
            for j, fname in enumerate(encoded_names)
            if j < coef_mat.shape[1]
        }
        opt_x = float(np.log(fit["selected_lambda"])) if fit["selected_lambda"] > 1e-12 else None
        chart = plot_line_curve(
            series_map,
            x_title="log(\u03bb)",
            y_title="Coefficients",
            legend_title="Feature",
            show_legend=opts.variable_trace_legend,
            optimal_x=opt_x,
            optimal_label=f"Selected \u03bb = {fit['selected_lambda']:.4g}",
            width=460,
        )
        report.plot("variable_trace", "Variable Trace Plot", chart)

    if opts.lambda_evaluation:
        chart = _plot_lambda_evaluation(
            fit["lambdas"],
            fit["cv_mse"],
            fit["cv_se"],
            lambda_min=fit["lambda_min"],
            lambda_1se=fit["lambda_1se"],
            show_legend=opts.lambda_evaluation_legend,
        )
        report.plot("lambda_evaluation", "Lambda Evaluation Plot", chart)

    return report


# ---------------------------------------------------------------------------
# 8. Support Vector Machine Regression (`mlRegressionSvm`)
# ---------------------------------------------------------------------------


class SvmRegressionOptions(RegressionBaseOptions):
    """Options for Support Vector Machine Regression (`mlRegressionSvm.qml`)."""

    weights: str = Field(default="linear", alias="weights")
    degree: float = Field(default=3.0, alias="degree")
    gamma: float = Field(default=1.0, alias="gamma")
    complexity_parameter: float = Field(default=0.0, alias="complexityParameter")
    tolerance: float = Field(default=0.001, alias="tolerance")
    epsilon: float = Field(default=0.01, alias="epsilon")
    cost: float = Field(default=1.0, alias="cost")
    max_cost: float = Field(default=5.0, alias="maxCost")

    support_vectors_table: bool = Field(default=False, alias="supportVectorsTable")
    optim_plot: bool = Field(default=False, alias="optimPlot")


_SVM_KERNEL_MAP: dict[str, tuple[str, str]] = {
    "linear": ("linear", "Linear"),
    "radial": ("rbf", "Radial"),
    "polynomial": ("poly", "Polynomial"),
    "sigmoid": ("sigmoid", "Sigmoid"),
}


@jasp.step(cache="auto")
def _fit_svm_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    *,
    model_optimization: str,
    model_valid: str,
    no_of_folds: int,
    uses_validation_split: bool,
    kernel_opt: str,
    degree: float,
    gamma: float,
    coef0: float,
    tol: float,
    epsilon: float,
    cost: float,
    max_cost: float,
    seed: int,
) -> dict[str, Any]:
    sk_kernel, kernel_label = _SVM_KERNEL_MAP.get(kernel_opt, ("linear", "Linear"))
    deg = max(1, int(round(degree)))
    gam: float | str = max(1e-6, float(gamma)) if sk_kernel != "linear" else "scale"
    c0 = float(coef0)
    tol_v = max(1e-6, float(tol))
    eps_v = max(0.0, float(epsilon))

    def _make_svr(c_val: float) -> SVR:
        return SVR(
            kernel=sk_kernel,
            C=max(1e-4, float(c_val)),
            epsilon=eps_v,
            degree=deg,
            gamma=gam,
            coef0=c0,
            tol=tol_v,
            max_iter=5000,
        )

    is_manual = model_optimization == "manual"
    cost_grid: list[float] = []
    train_mse_curve: list[float] = []
    val_mse_curve: list[float] = []
    valid_mse: float | None = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if is_manual:
            best_cost = max(1e-4, float(cost))
            model = _make_svr(best_cost).fit(X_train, y_train)
        else:
            hi_c = max(0.02, float(max_cost))
            lo_c = min(0.01, hi_c * 0.01)
            cost_grid = [float(c) for c in np.geomspace(lo_c, hi_c, 22)]

            if uses_validation_split:
                for c_val in cost_grid:
                    jasp.check_cancelled()
                    m = _make_svr(c_val).fit(X_train, y_train)
                    train_mse_curve.append(_mse(y_train, m.predict(X_train)))
                    val_mse_curve.append(_mse(y_val, m.predict(X_val)))
                best_idx = int(np.argmin(val_mse_curve))
                best_cost = cost_grid[best_idx]
                model = _make_svr(best_cost).fit(X_train, y_train)
                valid_mse = float(val_mse_curve[best_idx])
            else:
                splits = make_cv_splits(
                    X_train_val,
                    y_train_val,
                    task="regression",
                    model_valid=model_valid,
                    no_of_folds=no_of_folds,
                    seed=seed,
                )
                for c_val in cost_grid:
                    jasp.check_cancelled()
                    f_tr, f_va = [], []
                    for tr_i, va_i in splits:
                        m = _make_svr(c_val).fit(X_train_val[tr_i], y_train_val[tr_i])
                        f_tr.append(_mse(y_train_val[tr_i], m.predict(X_train_val[tr_i])))
                        f_va.append(_mse(y_train_val[va_i], m.predict(X_train_val[va_i])))
                    train_mse_curve.append(float(np.mean(f_tr)))
                    val_mse_curve.append(float(np.mean(f_va)))
                best_idx = int(np.argmin(val_mse_curve))
                best_cost = cost_grid[best_idx]
                model = _make_svr(best_cost).fit(X_train_val, y_train_val)
                valid_mse = float(val_mse_curve[best_idx])

    test_pred = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    all_pred = np.asarray(model.predict(X_all), dtype=np.float64).ravel()
    n_sv = int(model.support_.size)

    return {
        "estimator": model,
        "kernel_label": kernel_label,
        "best_cost": float(best_cost),
        "n_support_vectors": n_sv,
        "valid_mse": _safe_float(valid_mse),
        "test_pred": test_pred,
        "all_pred": all_pred,
        "cost_grid": cost_grid,
        "train_mse_curve": train_mse_curve,
        "val_mse_curve": val_mse_curve,
    }


def _svm_summary_columns(is_manual: bool) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="cost", label="Violation cost", type="number"),
        jasp.TableColumn(key="vectors", label="Support Vectors", type="int"),
        jasp.TableColumn(key="n_train", label="n(Train)", type="int"),
    ]
    if not is_manual:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if not is_manual:
        cols.append(jasp.TableColumn(key="valid_mse", label="Validation MSE", type="number"))
    cols.append(jasp.TableColumn(key="test_mse", label="Test MSE", type="number"))
    return cols


@jasp.analysis("mlRegressionSvm")
def ml_regression_svm(data: jasp.Dataset, opts: SvmRegressionOptions) -> jasp.Report:
    """Support Vector Machine Regression."""
    title = "Model Summary: Support Vector Machine Regression"
    is_manual = opts.model_optimization == "manual"
    summary_cols = _svm_summary_columns(is_manual)

    prep, err = _safe_prepare_regression(
        data,
        opts,
        title=title,
        summary_columns=summary_cols,
        uses_validation_split=not is_manual,
    )
    if err is not None:
        return err
    assert prep is not None

    seed = effective_seed(opts.set_seed, opts.seed)
    fit = _fit_svm_step(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        model_optimization=opts.model_optimization,
        model_valid=opts.model_valid,
        no_of_folds=opts.no_of_folds,
        uses_validation_split=prep.uses_validation_split,
        kernel_opt=opts.weights,
        degree=opts.degree,
        gamma=opts.gamma,
        coef0=opts.complexity_parameter,
        tol=opts.tolerance,
        epsilon=opts.epsilon,
        cost=opts.cost,
        max_cost=opts.max_cost,
        seed=seed,
    )

    test_pred: np.ndarray = fit["test_pred"]
    all_pred: np.ndarray = fit["all_pred"]
    test_mse = _safe_float(_mse(prep.y_test, test_pred))
    n_tr_d, n_va_d, n_te_d = _display_split_sizes(
        prep, is_manual=is_manual, model_valid=opts.model_valid, no_of_folds=opts.no_of_folds
    )

    row: dict[str, Any] = {
        "cost": _safe_float(fit["best_cost"]),
        "vectors": fit["n_support_vectors"],
        "n_train": n_tr_d,
        "n_test": n_te_d,
        "test_mse": test_mse,
    }
    if not is_manual:
        row["n_valid"] = n_va_d
        row["valid_mse"] = fit["valid_mse"]

    footnotes: list[str] = list(prep.warnings)
    if not is_manual:
        footnotes.append("The model is optimized with respect to the validation set mean squared error.")

    report = jasp.Report()
    report.table(
        "model_summary",
        title=title,
        columns=summary_cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, prefix="summary"),
    )

    add_regression_common_outputs(
        report,
        prep,
        opts,
        estimator=fit["estimator"],
        method="Support Vector Machine Regression",
        test_pred=test_pred,
        all_pred=all_pred,
        hyperparameters={
            "kernel": fit["kernel_label"],
            "C": fit["best_cost"],
            "epsilon": opts.epsilon,
        },
    )

    if opts.support_vectors_table:
        model: SVR = fit["estimator"]
        encoded_names: list[str] = prep.feature_schema["encoded_feature_names"]
        sv_idx = np.asarray(model.support_, dtype=np.int64)
        sv_mat = np.asarray(model.support_vectors_, dtype=np.float64)
        order = np.argsort(sv_idx)
        sv_idx = sv_idx[order]
        sv_mat = sv_mat[order]

        max_show = 50
        n_total_sv = int(sv_idx.size)
        show_n = min(n_total_sv, max_show)

        sv_cols = [jasp.TableColumn(key="row", label="Row", type="int")] + [
            jasp.TableColumn(key=f"sv_{j}", label=fname, type="number")
            for j, fname in enumerate(encoded_names)
        ]
        sv_rows: list[dict[str, Any]] = []
        for i in range(show_n):
            r: dict[str, Any] = {"row": int(sv_idx[i]) + 1}
            for j in range(len(encoded_names)):
                r[f"sv_{j}"] = _safe_float(sv_mat[i, j]) if j < sv_mat.shape[1] else None
            sv_rows.append(r)

        sv_footnotes = [f"Total number of support vectors: {n_total_sv}."]
        if n_total_sv > max_show:
            sv_footnotes.append(f"Displaying the first {max_show} support vectors.")
        report.table(
            "support_vectors",
            title="Support Vectors",
            columns=sv_cols,
            rows=sv_rows,
            footnotes=_make_footnotes(sv_footnotes, prefix="sv"),
        )

    if opts.optim_plot and not is_manual and fit["cost_grid"]:
        val_lbl = "Validation set" if prep.uses_validation_split else "Cross-validation"
        chart = plot_line_curve(
            {
                val_lbl: (fit["cost_grid"], fit["val_mse_curve"]),
                "Training set": (fit["cost_grid"], fit["train_mse_curve"]),
            },
            x_title="Cost of Constraints Violation (C)",
            y_title="Mean Squared Error",
            legend_title="Set",
            show_legend=True,
            show_points=True,
            optimal_x=fit["best_cost"],
            optimal_label=f"Optimal C = {fit['best_cost']:.4g}",
        )
        report.plot("optim_plot", "Mean Squared Error Plot", chart)

    return report


__all__ = [
    "JaspKnnKernel",
    "BoostingRegressionOptions",
    "DecisionTreeRegressionOptions",
    "KnnRegressionOptions",
    "LinearRegressionOptions",
    "NeuralNetworkRegressionOptions",
    "RandomForestRegressionOptions",
    "RegularizedRegressionOptions",
    "SvmRegressionOptions",
    "ml_regression_boosting",
    "ml_regression_decision_tree",
    "ml_regression_knn",
    "ml_regression_linear",
    "ml_regression_neural_network",
    "ml_regression_random_forest",
    "ml_regression_regularized",
    "ml_regression_svm",
]
