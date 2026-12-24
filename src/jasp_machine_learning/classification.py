"""Supervised Classification analyses (9) for NEO JASP Machine Learning."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import optimize, special, stats
from sklearn.covariance import MinCovDet
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import jasp

from ._common import (
    ClassificationBaseOptions,
    PreparedSupervisedData,
    add_classification_common_outputs,
    coerce_ci_level,
    coerce_layers,
    coerce_percent_fraction,
    effective_seed,
    make_cv_splits,
    prepare_supervised_data,
)
from ._model_artifact import predict_from_estimator
from ._plots import (
    plot_bar_importance,
    plot_decision_tree,
    plot_line_curve,
    plot_neural_network,
)


# ---------------------------------------------------------------------------
# Shared Helpers (clean floats, mode resolution, empty/error reports)
# ---------------------------------------------------------------------------


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _is_manual_mode(opts: ClassificationBaseOptions) -> bool:
    if opts.model_optimization == "manual":
        return True
    if opts.manual and not opts.optimized:
        return True
    return False


def _ready_check(opts: ClassificationBaseOptions, min_predictors: int = 1) -> bool:
    preds = [c for c in opts.predictors if c and c != opts.target]
    return bool(opts.target) and len(preds) >= min_predictors


def _make_footnotes(notes: list[str] | None, prefix: str = "fn") -> list[jasp.Footnote]:
    if not notes:
        return []
    return [jasp.Footnote(id=f"{prefix}_{i}", text=str(t)) for i, t in enumerate(notes) if t]


def _empty_summary_report(
    title: str,
    extra_columns: list[jasp.TableColumn],
    *,
    min_predictors: int = 1,
    has_validation: bool = False,
    after_columns: list[jasp.TableColumn] | None = None,
) -> jasp.Report:
    report = jasp.Report()
    cols = list(extra_columns) + [jasp.TableColumn(key="n_train", label="n(Train)", type="int")]
    if has_validation:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if has_validation:
        cols.append(jasp.TableColumn(key="valid_acc", label="Validation Accuracy", type="number"))
    cols.append(jasp.TableColumn(key="test_acc", label="Test Accuracy", type="number"))
    if after_columns:
        cols.extend(after_columns)
    noun = "feature variable" if min_predictors == 1 else "feature variables"
    report.table(
        "model_summary",
        title=f"Model Summary: {title}",
        columns=cols,
        rows=[],
        footnotes=_make_footnotes(
            [f"Please provide a target variable and at least {min_predictors} {noun}."],
            "empty",
        ),
    )
    return report


def _error_report(title: str, message: str) -> jasp.Report:
    report = jasp.Report()
    report.callout("input_error", message, level="warning", title=title)
    return report


def _add_classification_summary_table(
    report: jasp.Report,
    title: str,
    *,
    prep: PreparedSupervisedData,
    extra_columns: list[jasp.TableColumn],
    extra_values: dict[str, Any],
    test_acc: float,
    valid_acc: float | None = None,
    n_train_display: int | None = None,
    n_valid_display: int | None = None,
    after_columns: list[jasp.TableColumn] | None = None,
    after_values: dict[str, Any] | None = None,
    footnotes: list[str] | None = None,
) -> None:
    show_valid = valid_acc is not None
    cols = list(extra_columns) + [jasp.TableColumn(key="n_train", label="n(Train)", type="int")]
    if show_valid:
        cols.append(jasp.TableColumn(key="n_valid", label="n(Validation)", type="int"))
    cols.append(jasp.TableColumn(key="n_test", label="n(Test)", type="int"))
    if show_valid:
        cols.append(jasp.TableColumn(key="valid_acc", label="Validation Accuracy", type="number"))
    cols.append(jasp.TableColumn(key="test_acc", label="Test Accuracy", type="number"))
    if after_columns:
        cols.extend(after_columns)

    row: dict[str, Any] = dict(extra_values)
    row["n_train"] = int(n_train_display if n_train_display is not None else prep.n_train)
    if show_valid:
        row["n_valid"] = int(n_valid_display if n_valid_display is not None else prep.n_val)
    row["n_test"] = int(prep.n_test)
    if show_valid:
        row["valid_acc"] = _clean_float(valid_acc)
    row["test_acc"] = _clean_float(test_acc)
    if after_values:
        row.update(after_values)

    all_notes = list(footnotes or [])
    all_notes.extend(prep.warnings)
    report.table(
        "model_summary",
        title=f"Model Summary: {title}",
        columns=cols,
        rows=[row],
        footnotes=_make_footnotes(all_notes, "summary"),
    )


def _predict_indices_and_proba(
    estimator: Any,
    X: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict integer class indices `0..K-1` and aligned probability matrix."""
    levels = [str(i) for i in range(n_classes)]
    _, probs = predict_from_estimator(
        estimator, X, task="classification", class_levels=levels
    )
    assert probs is not None
    try:
        raw_pred = np.asarray(estimator.predict(X), dtype=np.int64).ravel()
        pred_idx = np.clip(raw_pred, 0, max(0, n_classes - 1))
    except Exception:
        pred_idx = np.argmax(probs, axis=1).astype(np.int64)
    return pred_idx, probs


def _aggregate_by_feature_groups(
    values: np.ndarray,
    col_groups: list[list[int]],
) -> np.ndarray:
    """Sum encoded-column importances back to raw predictor groups."""
    out = np.zeros(len(col_groups), dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64).ravel()
    for i, grp in enumerate(col_groups):
        valid = [c for c in grp if 0 <= c < arr.size]
        if valid:
            out[i] = float(np.sum(arr[valid]))
    return out


def _safe_log_loss(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    if p.shape[1] < n_classes:
        full = np.full((p.shape[0], n_classes), 1e-12, dtype=np.float64)
        full[:, : p.shape[1]] = p
        p = full
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    p = p / np.sum(p, axis=1, keepdims=True)
    return float(log_loss(y_true, p, labels=list(range(n_classes))))


# ---------------------------------------------------------------------------
# Picklable Top-Level Custom Estimators & Kernel Callables
# ---------------------------------------------------------------------------


@dataclass
class KnnKernelWeights:
    """Picklable distance-kernel weight callable supporting all 10 JASP/kknn kernels."""

    kernel: str = "rectangular"

    def __call__(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64)
        if d.ndim == 1:
            d_2d = d.reshape(1, -1)
            squeeze = True
        else:
            d_2d = d
            squeeze = False

        n_q, k = d_2d.shape
        if k == 0:
            return np.ones_like(d)

        kern = self.kernel.lower()
        if kern == "rectangular":
            w = np.ones((n_q, k), dtype=np.float64)
        elif kern == "inv":
            w = 1.0 / np.maximum(d_2d, 1e-6)
        elif kern == "rank":
            order = np.argsort(d_2d, axis=1)
            ranks = np.empty_like(order)
            row_idx = np.arange(n_q)[:, None]
            ranks[row_idx, order] = np.arange(k)[None, :]
            w = (float(k) - ranks.astype(np.float64)) / float(k)
            w = np.maximum(w, 1e-12)
        elif kern == "optimal":
            # Samworth (2012) / kknn optimal rank-based neighbor weights
            order = np.argsort(d_2d, axis=1)
            ranks = np.empty_like(order)
            row_idx = np.arange(n_q)[:, None]
            ranks[row_idx, order] = np.arange(1, k + 1)[None, :]
            r = ranks.astype(np.float64)
            w = np.maximum(2.0 * (1.0 - (2.0 * r - 1.0) / (2.0 * float(k))), 1e-12)
        else:
            d_max = np.max(d_2d, axis=1, keepdims=True)
            scale = np.where(d_max > 1e-12, d_max * 1.0001, 1.0)
            u = np.clip(d_2d / scale, 0.0, 1.0)
            zero_row = (d_max <= 1e-12).ravel()
            if kern == "triangular":
                w = np.maximum(1.0 - u, 1e-12)
            elif kern == "epanechnikov":
                w = np.maximum(0.75 * (1.0 - u**2), 1e-12)
            elif kern == "biweight":
                w = np.maximum((15.0 / 16.0) * (1.0 - u**2) ** 2, 1e-12)
            elif kern == "triweight":
                w = np.maximum((35.0 / 32.0) * (1.0 - u**2) ** 3, 1e-12)
            elif kern == "cos":
                w = np.maximum(np.cos(u * (np.pi / 2.0)), 1e-12)
            elif kern == "gaussian":
                w = np.maximum(np.exp(-0.5 * (u**2)) / np.sqrt(2.0 * np.pi), 1e-12)
            else:
                w = np.ones((n_q, k), dtype=np.float64)
            if np.any(zero_row):
                w[zero_row, :] = 1.0

        return w.ravel() if squeeze else w


def _knn_kernel_curve(kernel: str, x: np.ndarray) -> np.ndarray:
    """Analytical JASP/kknn weight curve on u in (0, 1] normalized by f(0.001)."""
    kern = kernel.lower()

    def _raw(u: np.ndarray) -> np.ndarray:
        if kern == "rectangular":
            return np.ones_like(u)
        if kern == "triangular":
            return np.maximum(1.0 - u, 0.0)
        if kern == "epanechnikov":
            return np.maximum(0.75 * (1.0 - u**2), 0.0)
        if kern == "biweight":
            return stats.beta.pdf((u + 1.0) / 2.0, 3.0, 3.0)
        if kern == "triweight":
            return stats.beta.pdf((u + 1.0) / 2.0, 4.0, 4.0)
        if kern == "cos":
            return np.maximum(np.cos(u * (np.pi / 2.0)), 0.0)
        if kern == "inv":
            return 1.0 / np.maximum(u, 1e-3)
        if kern == "gaussian":
            return stats.norm.pdf(u)
        return np.ones_like(u)

    ref = float(_raw(np.array([0.001], dtype=np.float64))[0])
    if not np.isfinite(ref) or abs(ref) < 1e-12:
        ref = 1.0
    return _raw(x) / ref


class BinaryGlmClassifier:
    """Picklable binary GLM classifier supporting logit, probit, cloglog, cauchit, and log links."""

    def __init__(
        self,
        link: str = "logit",
        fit_intercept: bool = True,
        ridge: float = 1e-6,
    ) -> None:
        self.link = link
        self.fit_intercept = bool(fit_intercept)
        self.ridge = float(ridge)
        self.classes_: np.ndarray = np.array([0, 1], dtype=np.int64)
        self.coef_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.se_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.z_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.p_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.converged_: bool = True

    @staticmethod
    def _inv_link_and_deriv(eta: np.ndarray, link: str) -> tuple[np.ndarray, np.ndarray]:
        eps = 1e-9
        if link == "probit":
            z = np.clip(eta, -8.0, 8.0)
            p = np.clip(stats.norm.cdf(z), eps, 1.0 - eps)
            dp = np.maximum(stats.norm.pdf(z), eps)
            return p, dp
        if link == "cloglog":
            z = np.clip(eta, -25.0, 3.6)
            ez = np.exp(z)
            ex = np.exp(-ez)
            p = np.clip(1.0 - ex, eps, 1.0 - eps)
            dp = np.maximum(ez * ex, eps)
            return p, dp
        if link == "cauchit":
            z = np.clip(eta, -1e4, 1e4)
            p = np.clip(np.arctan(z) / np.pi + 0.5, eps, 1.0 - eps)
            dp = np.maximum(1.0 / (np.pi * (1.0 + z**2)), eps)
            return p, dp
        if link == "log":
            z = np.clip(np.minimum(eta, -1e-6), -30.0, -1e-6)
            p = np.clip(np.exp(z), eps, 1.0 - eps)
            dp = np.maximum(p, eps)
            return p, dp
        # Default: logit
        z = np.clip(eta, -30.0, 30.0)
        p = np.clip(special.expit(z), eps, 1.0 - eps)
        dp = np.maximum(p * (1.0 - p), eps)
        return p, dp

    def _design(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if self.fit_intercept:
            return np.column_stack([np.ones(X_arr.shape[0], dtype=np.float64), X_arr])
        return X_arr

    def fit(self, X: np.ndarray, y: np.ndarray) -> BinaryGlmClassifier:
        Xd = self._design(X)
        y_arr = (np.asarray(y, dtype=np.int64).ravel() == 1).astype(np.float64)
        n, q = Xd.shape
        self.classes_ = np.array([0, 1], dtype=np.int64)

        pbar = float(np.clip(np.mean(y_arr), 0.02, 0.98))
        beta0 = np.zeros(q, dtype=np.float64)
        if self.fit_intercept:
            if self.link == "probit":
                beta0[0] = float(stats.norm.ppf(pbar))
            elif self.link == "cloglog":
                beta0[0] = float(np.log(-np.log(1.0 - pbar)))
            elif self.link == "cauchit":
                beta0[0] = float(np.tan(np.pi * (pbar - 0.5)))
            elif self.link == "log":
                beta0[0] = float(np.log(pbar))
            else:
                beta0[0] = float(np.log(pbar / (1.0 - pbar)))

        pen_mask = np.ones(q, dtype=np.float64)
        if self.fit_intercept:
            pen_mask[0] = 0.0

        link = self.link
        ridge = self.ridge

        def _obj_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = Xd @ beta
            p, dp = self._inv_link_and_deriv(eta, link)
            nll = -float(np.sum(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))
            nll += 0.5 * ridge * float(np.sum(pen_mask * (beta**2)))
            d_eta = ((p - y_arr) / (p * (1.0 - p))) * dp
            if link == "log":
                excess = np.maximum(eta + 1e-6, 0.0)
                nll += 50.0 * float(np.sum(excess**2))
                d_eta = np.where(eta > -1e-6, 100.0 * excess, d_eta)
            grad = Xd.T @ d_eta + ridge * pen_mask * beta
            return nll, grad

        res = optimize.minimize(
            _obj_and_grad,
            beta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        beta_hat = np.asarray(res.x, dtype=np.float64)
        if not np.all(np.isfinite(beta_hat)):
            beta_hat = beta0
        self.coef_ = beta_hat
        self.converged_ = bool(res.success)

        # Fisher information matrix I(beta) = X^T W X
        eta_hat = Xd @ beta_hat
        p_hat, dp_hat = self._inv_link_and_deriv(eta_hat, link)
        w = np.clip((dp_hat**2) / np.maximum(p_hat * (1.0 - p_hat), 1e-12), 1e-12, 1e6)
        info = (Xd.T * w) @ Xd + np.diag(ridge * pen_mask + 1e-9)
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(info)
        var = np.maximum(np.diag(cov), 1e-18)
        self.se_ = np.sqrt(var)
        self.z_ = np.where(self.se_ > 0, self.coef_ / self.se_, np.nan)
        self.p_ = 2.0 * stats.norm.sf(np.abs(self.z_))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xd = self._design(X)
        eta = Xd @ self.coef_
        p1, _ = self._inv_link_and_deriv(eta, self.link)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(np.int64)


class MixedNaiveBayesClassifier:
    """Picklable mixed Gaussian (numeric) + Laplace-smoothed Categorical Naive Bayes."""

    def __init__(
        self,
        is_categorical: list[bool],
        col_groups: list[list[int]],
        smoothing: float = 0.0,
    ) -> None:
        self.is_categorical = list(is_categorical)
        self.col_groups = [list(g) for g in col_groups]
        self.smoothing = max(0.0, float(smoothing))
        self.classes_: np.ndarray = np.array([], dtype=np.int64)
        self.class_priors_: np.ndarray = np.array([], dtype=np.float64)
        self.numeric_means_: dict[int, np.ndarray] = {}
        self.numeric_stds_: dict[int, np.ndarray] = {}
        self.numeric_fallback_std_: dict[int, float] = {}
        self.cat_probs_: dict[int, np.ndarray] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> MixedNaiveBayesClassifier:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        classes = np.unique(y_arr)
        self.classes_ = classes
        k = classes.size
        n = max(1, y_arr.size)

        counts = np.array([int(np.sum(y_arr == c)) for c in classes], dtype=np.float64)
        self.class_priors_ = np.maximum(counts / float(n), 1e-12)
        self.class_priors_ /= np.sum(self.class_priors_)

        self.numeric_means_ = {}
        self.numeric_stds_ = {}
        self.numeric_fallback_std_ = {}
        self.cat_probs_ = {}

        for f_idx, (is_cat, grp) in enumerate(zip(self.is_categorical, self.col_groups)):
            if not grp:
                continue
            if is_cat:
                n_lvls = len(grp)
                probs = np.zeros((k, n_lvls), dtype=np.float64)
                sub = X_arr[:, grp]
                for c_i, c_val in enumerate(classes):
                    mask = y_arr == c_val
                    n_c = float(np.sum(mask))
                    lvl_counts = np.sum(sub[mask, :] > 0.5, axis=0).astype(np.float64)
                    denom = n_c + self.smoothing * float(n_lvls)
                    if denom > 0:
                        probs[c_i, :] = (lvl_counts + self.smoothing) / denom
                    else:
                        probs[c_i, :] = 1.0 / max(1, n_lvls)
                self.cat_probs_[f_idx] = probs
            else:
                col = X_arr[:, grp[0]]
                g_std = float(np.std(col, ddof=1)) if col.size > 1 else 1.0
                if not np.isfinite(g_std) or g_std <= 1e-8:
                    g_std = 1.0
                self.numeric_fallback_std_[f_idx] = g_std
                means = np.zeros(k, dtype=np.float64)
                stds = np.zeros(k, dtype=np.float64)
                for c_i, c_val in enumerate(classes):
                    vals = col[y_arr == c_val]
                    means[c_i] = float(np.mean(vals)) if vals.size > 0 else 0.0
                    stds[c_i] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
                self.numeric_means_[f_idx] = means
                self.numeric_stds_[f_idx] = stds
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        k = self.classes_.size
        if n == 0:
            return np.zeros((0, k), dtype=np.float64)

        log_post = np.tile(np.log(np.maximum(self.class_priors_, 1e-15)), (n, 1))
        log_2pi = float(np.log(2.0 * np.pi))

        for f_idx, (is_cat, grp) in enumerate(zip(self.is_categorical, self.col_groups)):
            if not grp:
                continue
            if is_cat:
                probs = self.cat_probs_[f_idx]  # (k, L)
                log_p = np.log(np.maximum(probs, 1e-15))  # (k, L)
                sub = X_arr[:, grp]  # (n, L)
                # Multiply indicator matrix by log conditional probabilities
                log_post += sub @ log_p.T
            else:
                col = X_arr[:, grp[0]][:, None]  # (n, 1)
                means = self.numeric_means_[f_idx][None, :]  # (1, k)
                raw_stds = self.numeric_stds_[f_idx]
                fb = self.numeric_fallback_std_[f_idx]
                eff_stds = np.where(
                    np.isfinite(raw_stds) & (raw_stds > 1e-6),
                    raw_stds,
                    max(fb * 1e-2, 1e-3),
                )[None, :]
                var = eff_stds**2
                log_post += -0.5 * (log_2pi + np.log(var)) - 0.5 * ((col - means) ** 2) / var

        max_lp = np.max(log_post, axis=1, keepdims=True)
        exp_lp = np.exp(np.clip(log_post - max_lp, -500.0, 0.0))
        denom = np.maximum(np.sum(exp_lp, axis=1, keepdims=True), 1e-300)
        return exp_lp / denom

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


# ---------------------------------------------------------------------------
# 1. Boosting Classification
# ---------------------------------------------------------------------------


class BoostingClassificationOptions(ClassificationBaseOptions):
    shrinkage: float = Field(default=0.1, alias="shrinkage")
    interaction_depth: int = Field(default=1, alias="interactionDepth")
    min_observations_in_node: int = Field(default=10, alias="minObservationsInNode")
    bagging_fraction: float = Field(default=50.0, alias="baggingFraction")
    no_of_trees: int = Field(default=100, alias="noOfTrees")
    max_trees: int = Field(default=100, alias="maxTrees")
    out_of_bag_improvement_plot: bool = Field(default=False, alias="outOfBagImprovementPlot")
    deviance_plot: bool = Field(default=False, alias="deviancePlot")
    relative_influence_plot: bool = Field(default=False, alias="relativeInfluencePlot")


@jasp.step(cache="auto")
def _step_fit_boosting_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    is_manual: bool,
    no_of_trees: int,
    max_trees: int,
    shrinkage: float,
    interaction_depth: int,
    min_obs_leaf: int,
    subsample: float,
    model_valid: str,
    no_of_folds: int,
    seed: int,
) -> dict[str, Any]:
    lr = float(np.clip(shrinkage, 1e-4, 1.0))
    depth = max(1, int(interaction_depth))
    sub_eff = float(np.clip(subsample, 0.1, 0.95))

    def _make_gb(n_est: int, n_fit: int, rs: int) -> GradientBoostingClassifier:
        leaf = max(1, min(int(min_obs_leaf), max(1, n_fit // 3)))
        return GradientBoostingClassifier(
            n_estimators=max(1, int(n_est)),
            learning_rate=lr,
            max_depth=depth,
            min_samples_leaf=leaf,
            subsample=sub_eff,
            random_state=rs,
        )

    val_acc: float | None = None
    val_deviance: np.ndarray | None = None
    val_label = "Validation set"
    n_train_disp = int(X_train_val.shape[0])
    n_valid_disp = 0

    if is_manual:
        best_trees = max(1, int(no_of_trees))
        clf = _make_gb(best_trees, X_train_val.shape[0], seed).fit(X_train_val, y_train_val)
        train_dev = np.asarray(clf.train_score_, dtype=np.float64)
        oob_imp = np.asarray(getattr(clf, "oob_improvement_", np.zeros_like(train_dev)), dtype=np.float64)
    elif model_valid == "validationKFold":
        max_t = max(2, int(max_trees))
        splits = make_cv_splits(
            X_train_val,
            y_train_val,
            task="classification",
            model_valid="validationKFold",
            no_of_folds=no_of_folds,
            seed=seed,
        )
        fold_devs = np.zeros((len(splits), max_t), dtype=np.float64)
        fold_accs = np.zeros((len(splits), max_t), dtype=np.float64)
        with jasp.progress("Cross-validating boosting folds", total=len(splits)) as pb:
            for f_i, (tr_i, va_i) in enumerate(splits):
                jasp.check_cancelled()
                if np.unique(y_train_val[tr_i]).size < 2:
                    pb.advance(1)
                    continue
                gb_f = _make_gb(max_t, tr_i.size, seed + f_i).fit(X_train_val[tr_i], y_train_val[tr_i])
                for t_i, proba in enumerate(gb_f.staged_predict_proba(X_train_val[va_i])):
                    if t_i >= max_t:
                        break
                    # Align fold probabilities if fold missed a rare class
                    aligned = np.zeros((va_i.size, n_classes), dtype=np.float64)
                    for s_i, cls_v in enumerate(gb_f.classes_):
                        if 0 <= int(cls_v) < n_classes:
                            aligned[:, int(cls_v)] = proba[:, s_i]
                    fold_devs[f_i, t_i] = 2.0 * _safe_log_loss(y_train_val[va_i], aligned, n_classes)
                    fold_accs[f_i, t_i] = float(np.mean(np.argmax(aligned, axis=1) == y_train_val[va_i]))
                pb.advance(1)
        mean_dev = np.mean(fold_devs, axis=0)
        mean_acc = np.mean(fold_accs, axis=0)
        best_idx = int(np.argmin(mean_dev))
        best_trees = best_idx + 1
        val_acc = float(mean_acc[best_idx])
        val_deviance = mean_dev
        val_label = "Cross-validated"
        n_valid_disp = max(1, int(X_train_val.shape[0] // max(2, len(splits))))
        n_train_disp = int(X_train_val.shape[0]) - n_valid_disp
        clf = _make_gb(best_trees, X_train_val.shape[0], seed).fit(X_train_val, y_train_val)
        gb_full_for_curve = _make_gb(max_t, X_train_val.shape[0], seed).fit(X_train_val, y_train_val)
        train_dev = np.asarray(gb_full_for_curve.train_score_, dtype=np.float64)
        oob_imp = np.asarray(getattr(clf, "oob_improvement_", np.zeros(best_trees)), dtype=np.float64)
    else:
        max_t = max(2, int(max_trees))
        gb_full = _make_gb(max_t, X_train.shape[0], seed).fit(X_train, y_train)
        train_dev = np.asarray(gb_full.train_score_, dtype=np.float64)
        if X_val.shape[0] > 0:
            v_devs: list[float] = []
            v_accs: list[float] = []
            for proba in gb_full.staged_predict_proba(X_val):
                aligned = np.zeros((X_val.shape[0], n_classes), dtype=np.float64)
                for s_i, cls_v in enumerate(gb_full.classes_):
                    if 0 <= int(cls_v) < n_classes:
                        aligned[:, int(cls_v)] = proba[:, s_i]
                v_devs.append(2.0 * _safe_log_loss(y_val, aligned, n_classes))
                v_accs.append(float(np.mean(np.argmax(aligned, axis=1) == y_val)))
            val_deviance = np.asarray(v_devs, dtype=np.float64)
            best_idx = int(np.argmin(val_deviance))
            best_trees = best_idx + 1
            val_acc = float(v_accs[best_idx])
            n_train_disp = int(X_train.shape[0])
            n_valid_disp = int(X_val.shape[0])
        else:
            best_trees = max_t
        clf = _make_gb(best_trees, X_train.shape[0], seed).fit(X_train, y_train)
        oob_imp = np.asarray(getattr(clf, "oob_improvement_", np.zeros(best_trees)), dtype=np.float64)

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)
    return {
        "estimator": clf,
        "best_trees": int(best_trees),
        "val_acc": val_acc,
        "n_train_disp": n_train_disp,
        "n_valid_disp": n_valid_disp,
        "train_deviance": train_dev,
        "val_deviance": val_deviance,
        "val_label": val_label,
        "oob_improvement": oob_imp,
        "feature_importances": np.asarray(clf.feature_importances_, dtype=np.float64),
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationBoosting")
def ml_classification_boosting(
    data: jasp.Dataset, opts: BoostingClassificationOptions
) -> jasp.Report:
    """Gradient Boosting Classification."""
    title = "Boosting Classification"
    is_manual = _is_manual_mode(opts)
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [
                jasp.TableColumn(key="trees", label="Trees", type="int"),
                jasp.TableColumn(key="shrinkage", label="Shrinkage", type="number"),
            ],
            min_predictors=1,
            has_validation=not is_manual,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=(not is_manual),
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    sub_frac = coerce_percent_fraction(opts.bagging_fraction, 0.50)

    res = _step_fit_boosting_clf(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        is_manual,
        opts.no_of_trees,
        opts.max_trees,
        opts.shrinkage,
        opts.interaction_depth,
        opts.min_observations_in_node,
        sub_frac,
        opts.model_valid,
        opts.no_of_folds,
        seed,
    )

    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()
    footnotes: list[str] = []
    if not is_manual:
        footnotes.append("The number of trees is optimized by minimizing validation deviance.")

    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="trees", label="Trees", type="int"),
            jasp.TableColumn(key="shrinkage", label="Shrinkage", type="number"),
        ],
        extra_values={"trees": res["best_trees"], "shrinkage": _clean_float(opts.shrinkage)},
        test_acc=test_acc,
        valid_acc=res["val_acc"],
        n_train_display=res["n_train_disp"],
        n_valid_display=res["n_valid_disp"],
        footnotes=footnotes,
    )

    best_trees = res["best_trees"]
    lr = float(np.clip(opts.shrinkage, 1e-4, 1.0))
    depth = max(1, int(opts.interaction_depth))

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        leaf = max(1, min(opts.min_observations_in_node, max(1, x2.shape[0] // 3)))
        return GradientBoostingClassifier(
            n_estimators=min(best_trees, 80),
            learning_rate=lr,
            max_depth=depth,
            min_samples_leaf=leaf,
            subsample=float(np.clip(sub_frac, 0.2, 0.95)),
            random_state=seed,
        ).fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="Boosting",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={"Trees": best_trees, "Shrinkage": float(opts.shrinkage)},
        decision_fit_fn=_fit_2d,
    )

    if opts.out_of_bag_improvement_plot:
        oob = res["oob_improvement"]
        xs = np.arange(1, oob.size + 1, dtype=np.float64)
        dev_kind = "Multinomial" if len(prep.class_levels) > 2 else "Binomial"
        report.plot(
            "oob_improvement",
            "Out-of-bag Improvement Plot",
            plot_line_curve(
                {"OOB Improvement": (xs, oob)},
                x_title="Number of Trees",
                y_title=f"OOB Change in {dev_kind} Deviance",
                show_legend=False,
                show_points=oob.size <= 10,
            ),
        )

    if opts.deviance_plot:
        train_dev = res["train_deviance"]
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "Training": (np.arange(1, train_dev.size + 1, dtype=np.float64), train_dev)
        }
        if res["val_deviance"] is not None:
            vdev = res["val_deviance"]
            series[res["val_label"]] = (np.arange(1, vdev.size + 1, dtype=np.float64), vdev)
        dev_kind = "Multinomial" if len(prep.class_levels) > 2 else "Binomial"
        report.plot(
            "deviance",
            "Deviance Plot",
            plot_line_curve(
                series,
                x_title="Number of Trees",
                y_title=f"{dev_kind} Deviance",
                legend_title="Set",
                optimal_x=float(best_trees) if not is_manual else None,
                optimal_label=f"Optimal Trees = {best_trees}",
                show_points=train_dev.size <= 10,
            ),
        )

    if opts.relative_influence_plot:
        agg_imp = _aggregate_by_feature_groups(
            res["feature_importances"], prep.feature_schema["feature_col_groups"]
        )
        total = float(np.sum(agg_imp))
        rel_pct = (agg_imp / total * 100.0) if total > 0 else agg_imp
        report.plot(
            "relative_influence",
            "Relative Influence Plot",
            plot_bar_importance(
                prep.predictor_names,
                rel_pct,
                x_title="Relative Influence (%)",
            ),
        )

    return report


# ---------------------------------------------------------------------------
# 2. Decision Tree Classification
# ---------------------------------------------------------------------------


class DecisionTreeClassificationOptions(ClassificationBaseOptions):
    min_observations_for_split: int = Field(default=20, alias="minObservationsForSplit")
    min_observations_in_node: int = Field(default=7, alias="minObservationsInNode")
    interaction_depth: int = Field(default=30, alias="interactionDepth")
    complexity_parameter: float = Field(default=0.01, alias="complexityParameter")
    max_complexity_parameter: float = Field(default=1.0, alias="maxComplexityParameter")
    splits_table: bool = Field(default=False, alias="splitsTable")
    splits_tree_table: bool = Field(default=True, alias="splitsTreeTable")
    optim_plot: bool = Field(default=False, alias="optimPlot")
    decision_tree_plot: bool = Field(default=False, alias="decisionTreePlot")


def _extract_tree_splits(
    clf: DecisionTreeClassifier,
    encoded_names: list[str],
) -> list[dict[str, Any]]:
    tree = clf.tree_
    total_n = max(1.0, float(tree.n_node_samples[0]))
    rows: list[dict[str, Any]] = []
    for nid in range(tree.node_count):
        left = int(tree.children_left[nid])
        right = int(tree.children_right[nid])
        if left == right:
            continue
        f_idx = int(tree.feature[nid])
        fname = encoded_names[f_idx] if 0 <= f_idx < len(encoded_names) else f"X{f_idx}"
        n_node = int(tree.n_node_samples[nid])
        n_l = float(tree.n_node_samples[left])
        n_r = float(tree.n_node_samples[right])
        imp = (n_node / total_n) * (
            float(tree.impurity[nid])
            - (n_l / max(1.0, float(n_node))) * float(tree.impurity[left])
            - (n_r / max(1.0, float(n_node))) * float(tree.impurity[right])
        )
        rows.append(
            {
                "predictor": fname,
                "count": n_node,
                "index": _clean_float(tree.threshold[nid]),
                "improve": _clean_float(max(0.0, imp)),
            }
        )
    return rows


@jasp.step(cache="auto")
def _step_fit_decision_tree_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    is_manual: bool,
    min_obs_split: int,
    min_obs_leaf: int,
    max_depth: int,
    cp_manual: float,
    max_cp: float,
    seed: int,
) -> dict[str, Any]:
    ms = max(2, int(min_obs_split))
    ml = max(1, int(min_obs_leaf))
    md = max(1, int(max_depth))

    def _make_dt(alpha: float) -> DecisionTreeClassifier:
        return DecisionTreeClassifier(
            max_depth=md,
            min_samples_split=ms,
            min_samples_leaf=ml,
            ccp_alpha=max(0.0, float(alpha)),
            random_state=seed,
        )

    val_acc: float | None = None
    alpha_grid = np.array([], dtype=np.float64)
    val_accs = np.array([], dtype=np.float64)
    train_accs = np.array([], dtype=np.float64)
    n_train_disp = int(X_train_val.shape[0])
    n_valid_disp = 0

    if is_manual:
        best_alpha = max(0.0, float(cp_manual))
        clf = _make_dt(best_alpha).fit(X_train_val, y_train_val)
        unpruned = _make_dt(0.0).fit(X_train_val, y_train_val)
    else:
        max_a = max(0.01, float(max_cp))
        fit_X, fit_y = (X_train, y_train) if X_val.shape[0] > 0 else (X_train_val, y_train_val)
        unpruned = _make_dt(0.0).fit(fit_X, fit_y)
        path = unpruned.cost_complexity_pruning_path(fit_X, fit_y)
        path_alphas = np.asarray(path["ccp_alphas"], dtype=np.float64)
        path_alphas = path_alphas[(path_alphas >= 0.0) & (path_alphas <= max_a)]
        base_grid = np.linspace(0.0, max_a, 31)
        alpha_grid = np.unique(np.round(np.concatenate([base_grid, path_alphas]), 6))
        if alpha_grid.size > 60:
            idx = np.linspace(0, alpha_grid.size - 1, 60).round().astype(int)
            alpha_grid = np.unique(alpha_grid[idx])

        val_accs = np.zeros(alpha_grid.size, dtype=np.float64)
        train_accs = np.zeros(alpha_grid.size, dtype=np.float64)
        for i, a in enumerate(alpha_grid):
            jasp.check_cancelled()
            dt = _make_dt(float(a)).fit(fit_X, fit_y)
            train_accs[i] = float(np.mean(dt.predict(fit_X) == fit_y))
            if X_val.shape[0] > 0:
                val_accs[i] = float(np.mean(dt.predict(X_val) == y_val))
            else:
                val_accs[i] = train_accs[i]

        best_i = int(np.argmax(val_accs))
        best_alpha = float(alpha_grid[best_i])
        val_acc = float(val_accs[best_i])
        clf = _make_dt(best_alpha).fit(fit_X, fit_y)
        n_train_disp = int(fit_X.shape[0])
        n_valid_disp = int(X_val.shape[0])

    n_splits = int(np.sum(clf.tree_.children_left != clf.tree_.children_right))
    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)

    return {
        "estimator": clf,
        "unpruned": unpruned,
        "best_alpha": best_alpha,
        "n_splits": n_splits,
        "val_acc": val_acc,
        "n_train_disp": n_train_disp,
        "n_valid_disp": n_valid_disp,
        "alpha_grid": alpha_grid,
        "val_accs": val_accs,
        "train_accs": train_accs,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationDecisionTree")
def ml_classification_decision_tree(
    data: jasp.Dataset, opts: DecisionTreeClassificationOptions
) -> jasp.Report:
    """Decision Tree Classification."""
    title = "Decision Tree Classification"
    is_manual = _is_manual_mode(opts)
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [
                jasp.TableColumn(key="penalty", label="Complexity penalty", type="number"),
                jasp.TableColumn(key="splits", label="Splits", type="int"),
            ],
            min_predictors=1,
            has_validation=not is_manual,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=(not is_manual),
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    res = _step_fit_decision_tree_clf(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        is_manual,
        opts.min_observations_for_split,
        opts.min_observations_in_node,
        opts.interaction_depth,
        opts.complexity_parameter,
        opts.max_complexity_parameter,
        seed,
    )

    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()
    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="penalty", label="Complexity penalty", type="number"),
            jasp.TableColumn(key="splits", label="Splits", type="int"),
        ],
        extra_values={
            "penalty": _clean_float(res["best_alpha"]),
            "splits": int(res["n_splits"]),
        },
        test_acc=test_acc,
        valid_acc=res["val_acc"],
        n_train_display=res["n_train_disp"],
        n_valid_display=res["n_valid_disp"],
        footnotes=(
            ["The complexity penalty is optimized with respect to validation set accuracy."]
            if not is_manual
            else []
        ),
    )

    best_alpha = res["best_alpha"]
    ms = max(2, int(opts.min_observations_for_split))
    ml = max(1, int(opts.min_observations_in_node))
    md = max(1, int(opts.interaction_depth))

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        return DecisionTreeClassifier(
            max_depth=md,
            min_samples_split=ms,
            min_samples_leaf=ml,
            ccp_alpha=best_alpha,
            random_state=seed,
        ).fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="Decision Tree",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={"Complexity penalty": best_alpha, "Splits": res["n_splits"]},
        decision_fit_fn=_fit_2d,
    )

    if opts.splits_table:
        tree_src = res["estimator"] if opts.splits_tree_table else res["unpruned"]
        split_rows = _extract_tree_splits(
            tree_src, prep.feature_schema["encoded_feature_names"]
        )
        split_notes: list[str] = []
        if not split_rows:
            split_notes.append("No splits were made in the tree.")
        elif opts.splits_tree_table:
            split_notes.append("Showing splits included in the pruned tree.")
        else:
            split_notes.append("Showing all attempted splits before cost-complexity pruning.")
        report.table(
            "splits_table",
            title="Splits in Tree",
            columns=[
                jasp.TableColumn(key="predictor", label="Feature", type="string"),
                jasp.TableColumn(key="count", label="Obs. in Split", type="int"),
                jasp.TableColumn(key="index", label="Split Point", type="number"),
                jasp.TableColumn(key="improve", label="Improvement", type="number"),
            ],
            rows=split_rows,
            footnotes=_make_footnotes(split_notes, "splits"),
        )

    if opts.optim_plot and not is_manual and res["alpha_grid"].size > 0:
        report.plot(
            "optim_plot",
            "Classification Accuracy Plot",
            plot_line_curve(
                {
                    "Validation set": (res["alpha_grid"], res["val_accs"]),
                    "Training set": (res["alpha_grid"], res["train_accs"]),
                },
                x_title="Complexity Penalty",
                y_title="Classification Accuracy",
                legend_title="Set",
                optimal_x=best_alpha,
                optimal_label=f"Optimal α = {best_alpha:.4g}",
            ),
        )

    if opts.decision_tree_plot:
        report.plot(
            "decision_tree_plot",
            "Decision Tree Plot",
            plot_decision_tree(
                res["estimator"],
                prep.feature_schema["encoded_feature_names"],
                class_levels=prep.class_levels,
            ),
        )

    return report


# ---------------------------------------------------------------------------
# 3. K-Nearest Neighbors Classification
# ---------------------------------------------------------------------------


_KNN_WEIGHT_LABELS: dict[str, str] = {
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


class KnnClassificationOptions(ClassificationBaseOptions):
    weights: str = Field(default="rectangular", alias="weights")
    distance_parameter_manual: int = Field(default=2, alias="distanceParameterManual")
    no_of_nearest_neighbours: int = Field(default=3, alias="noOfNearestNeighbours")
    max_nearest_neighbors: int = Field(default=10, alias="maxNearestNeighbors")
    error_vs_k_plot: bool = Field(default=False, alias="errorVsKPlot")
    weights_plot: bool = Field(default=False, alias="weightsPlot")

    @field_validator("distance_parameter_manual", mode="before")
    @classmethod
    def _coerce_dist(cls, v: Any) -> int:
        try:
            return 1 if int(float(v)) == 1 else 2
        except (TypeError, ValueError):
            return 2


@jasp.step(cache="auto")
def _step_fit_knn_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    is_manual: bool,
    k_manual: int,
    max_k_opt: int,
    kernel: str,
    p_dist: int,
    model_valid: str,
    no_of_folds: int,
    seed: int,
) -> dict[str, Any]:
    weight_fn: Any = "uniform" if kernel == "rectangular" else KnnKernelWeights(kernel)
    p_eff = 1 if int(p_dist) == 1 else 2

    def _make_knn(k_val: int) -> KNeighborsClassifier:
        return KNeighborsClassifier(
            n_neighbors=max(1, int(k_val)),
            weights=weight_fn,
            metric="minkowski",
            p=p_eff,
        )

    val_acc: float | None = None
    k_grid = np.array([], dtype=np.int64)
    val_accs = np.array([], dtype=np.float64)
    train_accs: np.ndarray | None = None
    n_train_disp = int(X_train_val.shape[0])
    n_valid_disp = 0

    if is_manual:
        best_k = max(1, min(int(k_manual), int(X_train_val.shape[0])))
        clf = _make_knn(best_k).fit(X_train_val, y_train_val)
    elif model_valid in ("validationKFold", "validationLeaveOneOut"):
        splits = make_cv_splits(
            X_train_val,
            y_train_val,
            task="classification",
            model_valid=model_valid,
            no_of_folds=no_of_folds,
            seed=seed,
        )
        min_fold_train = min(tr.size for tr, _ in splits)
        max_k = max(1, min(int(max_k_opt), max(1, min_fold_train)))
        k_grid = np.arange(1, max_k + 1, dtype=np.int64)
        val_accs = np.zeros(k_grid.size, dtype=np.float64)
        for i, k_val in enumerate(k_grid):
            jasp.check_cancelled()
            correct = 0
            total = 0
            for tr_i, va_i in splits:
                m = _make_knn(int(k_val)).fit(X_train_val[tr_i], y_train_val[tr_i])
                preds = m.predict(X_train_val[va_i])
                correct += int(np.sum(preds == y_train_val[va_i]))
                total += int(va_i.size)
            val_accs[i] = correct / max(1, total)
        best_i = int(np.argmax(val_accs))
        best_k = int(k_grid[best_i])
        val_acc = float(val_accs[best_i])
        clf = _make_knn(best_k).fit(X_train_val, y_train_val)
        n_valid_disp = 1 if model_valid == "validationLeaveOneOut" else max(1, int(X_train_val.shape[0] // max(2, len(splits))))
        n_train_disp = int(X_train_val.shape[0]) - n_valid_disp
    else:
        fit_X, fit_y = (X_train, y_train) if X_val.shape[0] > 0 else (X_train_val, y_train_val)
        max_k = max(1, min(int(max_k_opt), max(1, int(fit_X.shape[0]) - 1)))
        k_grid = np.arange(1, max_k + 1, dtype=np.int64)
        val_accs = np.zeros(k_grid.size, dtype=np.float64)
        train_accs = np.zeros(k_grid.size, dtype=np.float64)
        for i, k_val in enumerate(k_grid):
            jasp.check_cancelled()
            m = _make_knn(int(k_val)).fit(fit_X, fit_y)
            train_accs[i] = float(np.mean(m.predict(fit_X) == fit_y))
            if X_val.shape[0] > 0:
                val_accs[i] = float(np.mean(m.predict(X_val) == y_val))
            else:
                val_accs[i] = train_accs[i]
        best_i = int(np.argmax(val_accs))
        best_k = int(k_grid[best_i])
        val_acc = float(val_accs[best_i])
        clf = _make_knn(best_k).fit(fit_X, fit_y)
        n_train_disp = int(fit_X.shape[0])
        n_valid_disp = int(X_val.shape[0])

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)
    return {
        "estimator": clf,
        "best_k": best_k,
        "val_acc": val_acc,
        "n_train_disp": n_train_disp,
        "n_valid_disp": n_valid_disp,
        "k_grid": k_grid,
        "val_accs": val_accs,
        "train_accs": train_accs,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationKnn")
def ml_classification_knn(
    data: jasp.Dataset, opts: KnnClassificationOptions
) -> jasp.Report:
    """K-Nearest Neighbors Classification."""
    title = "K-Nearest Neighbors Classification"
    is_manual = _is_manual_mode(opts)
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [
                jasp.TableColumn(key="nn", label="Nearest neighbors", type="int"),
                jasp.TableColumn(key="weights", label="Weights", type="string"),
                jasp.TableColumn(key="distance", label="Distance", type="string"),
            ],
            min_predictors=1,
            has_validation=not is_manual,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=(not is_manual),
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    kernel = opts.weights or "rectangular"
    dist_label = "Manhattan" if opts.distance_parameter_manual == 1 else "Euclidean"

    res = _step_fit_knn_clf(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        is_manual,
        opts.no_of_nearest_neighbours,
        opts.max_nearest_neighbors,
        kernel,
        opts.distance_parameter_manual,
        opts.model_valid,
        opts.no_of_folds,
        seed,
    )

    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()
    footnotes: list[str] = []
    if not is_manual:
        footnotes.append("The model is optimized with respect to validation set accuracy.")
        if res["best_k"] == opts.max_nearest_neighbors:
            footnotes.append(
                "The optimum number of nearest neighbors is the maximum number. "
                "You might want to adjust the range of optimization."
            )

    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="nn", label="Nearest neighbors", type="int"),
            jasp.TableColumn(key="weights", label="Weights", type="string"),
            jasp.TableColumn(key="distance", label="Distance", type="string"),
        ],
        extra_values={
            "nn": res["best_k"],
            "weights": _KNN_WEIGHT_LABELS.get(kernel, kernel),
            "distance": dist_label,
        },
        test_acc=test_acc,
        valid_acc=res["val_acc"],
        n_train_display=res["n_train_disp"],
        n_valid_display=res["n_valid_disp"],
        footnotes=footnotes,
    )

    best_k = res["best_k"]
    weight_fn: Any = "uniform" if kernel == "rectangular" else KnnKernelWeights(kernel)
    p_eff = 1 if opts.distance_parameter_manual == 1 else 2

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        return KNeighborsClassifier(
            n_neighbors=max(1, min(best_k, x2.shape[0])),
            weights=weight_fn,
            metric="minkowski",
            p=p_eff,
        ).fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="K-Nearest Neighbors",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={
            "Nearest Neighbors": best_k,
            "Weights": _KNN_WEIGHT_LABELS.get(kernel, kernel),
            "Distance": dist_label,
        },
        decision_fit_fn=_fit_2d,
    )

    if opts.error_vs_k_plot and not is_manual and res["k_grid"].size > 0:
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "Validation set": (res["k_grid"].astype(np.float64), res["val_accs"])
        }
        if res["train_accs"] is not None:
            series["Training set"] = (res["k_grid"].astype(np.float64), res["train_accs"])
        report.plot(
            "error_vs_k",
            "Classification Accuracy Plot",
            plot_line_curve(
                series,
                x_title="Number of Nearest Neighbors",
                y_title="Classification Accuracy",
                legend_title="Set",
                optimal_x=float(best_k),
                optimal_label=f"Optimal k = {best_k}",
                show_points=res["k_grid"].size <= 25,
            ),
        )

    if opts.weights_plot:
        w_label = _KNN_WEIGHT_LABELS.get(kernel, kernel)
        if kernel in ("rank", "optimal"):
            ranks = np.arange(1, max(2, best_k) + 1, dtype=np.float64)
            w_vals = KnnKernelWeights(kernel)(ranks.reshape(1, -1)).ravel()
            w_vals = w_vals / max(1e-12, float(np.max(w_vals)))
            report.plot(
                "weights_plot",
                f"{w_label} Weight Function",
                plot_line_curve(
                    {w_label: (ranks, w_vals)},
                    x_title="Neighbor Rank",
                    y_title="Relative Weight",
                    show_legend=False,
                    show_points=True,
                ),
            )
        else:
            u = np.linspace(0.001, 1.0, 120)
            y_w = _knn_kernel_curve(kernel, u)
            report.plot(
                "weights_plot",
                f"{w_label} Weight Function",
                plot_line_curve(
                    {w_label: (u, y_w)},
                    x_title="Proportion of Max. Distance",
                    y_title="Relative Weight",
                    show_legend=False,
                ),
            )

    return report


# ---------------------------------------------------------------------------
# 4. Linear Discriminant Analysis (LDA) Classification
# ---------------------------------------------------------------------------


_LDA_METHOD_LABELS: dict[str, str] = {
    "moment": "Moment",
    "mle": "MLE",
    "covMve": "MVE",
    "t": "t",
}


class LdaClassificationOptions(ClassificationBaseOptions):
    predictors: list[str] = jasp.Vars(alias="predictors", min_numeric_levels=1)
    estimation_method: str = Field(default="moment", alias="estimationMethod")
    coefficients_table: bool = Field(default=False, alias="coefficientsTable")
    prior_table: bool = Field(default=False, alias="priorTable")
    mean_table: bool = Field(default=False, alias="meanTable")
    matrix_plot: bool = Field(default=False, alias="matrixPlot")
    plot_densities: bool = Field(default=True, alias="plotDensities")
    plot_statistics: bool = Field(default=True, alias="plotStatistics")
    manova_table: bool = Field(default=False, alias="manovaTable")
    box_test: bool = Field(default=False, alias="boxTest")
    multicol_table: bool = Field(default=False, alias="multicolTable")
    multinormal_table: bool = Field(default=False, alias="multinormalTable")
    model_optimization: str = Field(default="manual", alias="modelOptimization")
    manual: bool = Field(default=True, alias="manual")


@jasp.step(cache="auto")
def _step_fit_lda_clf(
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    estimation_method: str,
    seed: int,
) -> dict[str, Any]:
    note: str | None = None
    n_samples, p = X_train_val.shape
    n_ld = max(1, min(p, n_classes - 1))

    clf: LinearDiscriminantAnalysis | None = None
    if estimation_method == "covMve":
        try:
            if n_samples > p + n_classes + 2:
                clf = LinearDiscriminantAnalysis(
                    solver="eigen",
                    covariance_estimator=MinCovDet(random_state=seed),
                    store_covariance=True,
                ).fit(X_train_val, y_train_val)
                note = "MVE estimation uses Minimum Covariance Determinant (MinCovDet) robust covariance."
        except Exception:
            clf = None
        if clf is None:
            try:
                clf = LinearDiscriminantAnalysis(
                    solver="eigen", shrinkage="auto", store_covariance=True
                ).fit(X_train_val, y_train_val)
                note = "MVE covariance was near-singular; Ledoit-Wolf shrinkage covariance was used."
            except Exception:
                clf = None
    elif estimation_method == "t":
        try:
            clf = LinearDiscriminantAnalysis(
                solver="eigen", shrinkage="auto", store_covariance=True
            ).fit(X_train_val, y_train_val)
            note = (
                "Robust 't' covariance estimation is approximated via Ledoit-Wolf "
                "eigenvalue shrinkage in scikit-learn."
            )
        except Exception:
            clf = None
    elif estimation_method == "mle":
        clf = LinearDiscriminantAnalysis(solver="svd", store_covariance=True).fit(
            X_train_val, y_train_val
        )

    if clf is None:
        clf = LinearDiscriminantAnalysis(solver="svd", store_covariance=True).fit(
            X_train_val, y_train_val
        )

    raw_scalings = np.asarray(clf.scalings_, dtype=np.float64)
    if raw_scalings.ndim == 1:
        raw_scalings = raw_scalings.reshape(-1, 1)
    n_ld_eff = min(n_ld, raw_scalings.shape[1])
    scalings = raw_scalings[:, :n_ld_eff].copy()

    # Adjust scaling divisor slightly for MLE vs unbiased moment (matches MASS::lda)
    if estimation_method == "mle" and n_samples > n_classes:
        scalings = scalings * float(np.sqrt(n_samples / max(1, n_samples - n_classes)))

    ld_scores = np.asarray(clf.transform(X_train_val), dtype=np.float64)
    if ld_scores.ndim == 1:
        ld_scores = ld_scores.reshape(-1, 1)
    ld_scores = ld_scores[:, :n_ld_eff]

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)

    return {
        "estimator": clf,
        "n_ld": int(n_ld_eff),
        "scalings": scalings,
        "means": np.asarray(clf.means_, dtype=np.float64),
        "priors": np.asarray(clf.priors_, dtype=np.float64),
        "ld_scores": ld_scores,
        "note": note,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


def _compute_lda_manova(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Overall Wilks' Lambda (Rao's F approx) + per-feature one-way ANOVA tests."""
    n, p = X.shape
    classes = np.unique(y)
    k = classes.size
    df_h = k - 1
    df_e = n - k
    rows: list[dict[str, Any]] = []

    if df_h >= 1 and df_e >= 1:
        grand_mean = np.mean(X, axis=0)
        T = (X - grand_mean).T @ (X - grand_mean)
        W = np.zeros((p, p), dtype=np.float64)
        for c in classes:
            Xc = X[y == c]
            if Xc.shape[0] > 0:
                diff = Xc - np.mean(Xc, axis=0)
                W += diff.T @ diff
        sign_w, logdet_w = np.linalg.slogdet(W)
        sign_t, logdet_t = np.linalg.slogdet(T)
        if sign_w > 0 and sign_t > 0:
            lam = float(np.clip(np.exp(logdet_w - logdet_t), 1e-15, 1.0))
            # Rao's F approximation for Wilks' Lambda
            denom_s = p**2 + df_h**2 - 5
            if p * df_h == 2 or denom_s <= 0:
                s = 1.0
            else:
                s = float(np.sqrt((p**2 * df_h**2 - 4.0) / denom_s))
            m = df_e + df_h - 0.5 * (p + df_h + 1.0)
            df1_rao = float(p * df_h)
            df2_rao = float(m * s - 0.5 * df1_rao + 1.0)
            if df2_rao > 0 and lam < 1.0:
                lam_root = lam ** (1.0 / s)
                f_rao = ((1.0 - lam_root) / max(lam_root, 1e-15)) * (df2_rao / df1_rao)
                p_rao = float(stats.f.sf(f_rao, df1_rao, df2_rao))
            else:
                f_rao = 0.0
                p_rao = 1.0
            rows.append(
                {
                    "variable": "Overall (Wilks' Λ)",
                    "wilks": _clean_float(lam),
                    "f": _clean_float(f_rao),
                    "df1": _clean_float(df1_rao),
                    "df2": _clean_float(df2_rao),
                    "p": _clean_float(p_rao),
                }
            )

    for j, fname in enumerate(feature_names):
        col = X[:, j]
        gm = float(np.mean(col))
        ss_t = float(np.sum((col - gm) ** 2))
        ss_w = 0.0
        for c in classes:
            vals = col[y == c]
            if vals.size > 0:
                ss_w += float(np.sum((vals - np.mean(vals)) ** 2))
        ss_b = max(0.0, ss_t - ss_w)
        if ss_t > 1e-15 and df_h >= 1 and df_e >= 1:
            lam_j = float(np.clip(ss_w / ss_t, 0.0, 1.0))
            ms_b = ss_b / df_h
            ms_w = ss_w / df_e
            f_j = ms_b / ms_w if ms_w > 1e-15 else None
            p_j = float(stats.f.sf(f_j, df_h, df_e)) if f_j is not None else None
        else:
            lam_j, f_j, p_j = None, None, None
        rows.append(
            {
                "variable": fname,
                "wilks": _clean_float(lam_j),
                "f": _clean_float(f_j),
                "df1": float(df_h),
                "df2": float(df_e),
                "p": _clean_float(p_j),
            }
        )
    return rows


def _compute_box_m(X: np.ndarray, y: np.ndarray) -> tuple[dict[str, Any], list[str]]:
    """Box's M test for equality of covariance matrices (exact match to biotools::boxM)."""
    classes = np.unique(y)
    k = classes.size
    p = X.shape[1]
    notes = ["The null hypothesis specifies equal covariance matrices."]

    dfs: list[int] = []
    covs: list[np.ndarray] = []
    for c in classes:
        Xc = X[y == c]
        if Xc.shape[0] < 2:
            notes.append(
                "One or more classes have fewer than 2 observations; Box's M cannot be computed."
            )
            return {"test": "Box's M", "m": None, "chi2": None, "df": None, "p": None}, notes
        df_c = Xc.shape[0] - 1
        cov_c = np.atleast_2d(np.cov(Xc, rowvar=False, ddof=1))
        dfs.append(df_c)
        covs.append(cov_c)

    sum_df = float(sum(dfs))
    pooled = sum(df_c * cov_c for df_c, cov_c in zip(dfs, covs)) / sum_df

    sign_p, logdet_p = np.linalg.slogdet(pooled)
    logdets: list[float] = []
    for cov_c in covs:
        s_c, ld_c = np.linalg.slogdet(cov_c)
        if s_c <= 0 or not np.isfinite(ld_c):
            notes.append("At least one class covariance matrix is singular; Box's M is undefined.")
            return {"test": "Box's M", "m": None, "chi2": None, "df": None, "p": None}, notes
        logdets.append(float(ld_c))

    if sign_p <= 0 or not np.isfinite(logdet_p):
        notes.append("Pooled covariance matrix is singular; Box's M is undefined.")
        return {"test": "Box's M", "m": None, "chi2": None, "df": None, "p": None}, notes

    m_stat = sum_df * float(logdet_p) - sum(df_c * ld_c for df_c, ld_c in zip(dfs, logdets))
    sum_inv_df = sum(1.0 / float(df_c) for df_c in dfs)
    c0 = ((2.0 * p**2 + 3.0 * p - 1.0) / (6.0 * (p + 1.0) * max(1, k - 1))) * (
        sum_inv_df - 1.0 / sum_df
    )
    chi2_val = max(0.0, m_stat * (1.0 - c0))
    df_chi = int((p * (p + 1) // 2) * max(1, k - 1))
    pval = float(stats.chi2.sf(chi2_val, df_chi)) if df_chi > 0 else None
    return (
        {
            "test": "Box's M",
            "m": _clean_float(m_stat),
            "chi2": _clean_float(chi2_val),
            "df": df_chi,
            "p": _clean_float(pval),
        },
        notes,
    )


def _compute_multicollinearity(
    X: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Compute Tolerance (1 - R^2) and VIF (1 / Tolerance) per feature."""
    n, p = X.shape
    if p == 1:
        return [{"feature": feature_names[0], "tolerance": 1.0, "vif": 1.0}]

    rows: list[dict[str, Any]] = []
    Xc = X - np.mean(X, axis=0)
    for j, fname in enumerate(feature_names):
        yj = Xc[:, j]
        ss_tot = float(np.sum(yj**2))
        if ss_tot <= 1e-15:
            rows.append({"feature": fname, "tolerance": 0.0, "vif": None})
            continue
        X_other = np.delete(Xc, j, axis=1)
        coef, *_ = np.linalg.lstsq(X_other, yj, rcond=None)
        resid = yj - X_other @ coef
        ss_res = float(np.sum(resid**2))
        r2 = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))
        tol = float(max(0.0, 1.0 - r2))
        vif = float(1.0 / tol) if tol > 1e-12 else None
        rows.append(
            {
                "feature": fname,
                "tolerance": _clean_float(tol),
                "vif": _clean_float(vif),
            }
        )
    return rows


def _compute_mardia_multinormality(X: np.ndarray) -> tuple[list[dict[str, Any]], list[str]]:
    """Mardia's multivariate skewness and kurtosis tests."""
    n, p = X.shape
    notes = [
        "Both p-values of the skewness and kurtosis statistics should be > 0.05 to conclude multivariate normality."
    ]
    if n < p + 2:
        notes.append("Insufficient observations to compute Mardia's multivariate normality tests.")
        return [
            {"type": "Mardia Skewness", "statistic": None, "p": None},
            {"type": "Mardia Kurtosis", "statistic": None, "p": None},
        ], notes

    D = X - np.mean(X, axis=0)
    S = (D.T @ D) / float(n)
    S_inv = np.linalg.pinv(S)
    M = D @ S_inv @ D.T

    b1p = float(np.mean(M**3))
    skew_stat = (n / 6.0) * b1p
    if n < 20:
        c = ((p + 1.0) * (n + 1.0) * (n + 3.0)) / max(
            1e-9, n * ((n + 1.0) * (p + 1.0) - 6.0)
        )
        skew_stat *= c
    df_skew = p * (p + 1) * (p + 2) / 6.0
    p_skew = float(stats.chi2.sf(max(0.0, skew_stat), df_skew)) if df_skew > 0 else None

    b2p = float(np.mean(np.diag(M) ** 2))
    exp_k = p * (p + 2.0)
    sd_k = float(np.sqrt(8.0 * p * (p + 2.0) / float(n)))
    z_kurt = (b2p - exp_k) / max(sd_k, 1e-12)
    p_kurt = float(2.0 * stats.norm.sf(abs(z_kurt)))

    return [
        {
            "type": "Mardia Skewness",
            "statistic": _clean_float(skew_stat),
            "p": _clean_float(p_skew),
        },
        {
            "type": "Mardia Kurtosis",
            "statistic": _clean_float(z_kurt),
            "p": _clean_float(p_kurt),
        },
    ], notes


def _plot_lda_matrix(
    ld_scores: np.ndarray,
    y_train: np.ndarray,
    class_levels: list[str],
    target_name: str,
    *,
    show_densities: bool,
    show_scatter: bool,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart:
    """Linear Discriminant matrix plot respecting `plotDensities` and `plotStatistics`."""
    n_ld = min(ld_scores.shape[1], 5)
    labels = [class_levels[int(i)] for i in y_train]
    lbl_arr = np.array(labels, dtype=object)
    ld_names = [f"LD{i + 1}" for i in range(n_ld)]

    def _kde_panel(
        col_idx: int,
        x_title: str | None,
        y_title: str | None,
        width: int,
        height: int,
    ) -> alt.Chart:
        col = ld_scores[:, col_idx]
        lo, hi = float(np.min(col)), float(np.max(col))
        span = max(1e-6, hi - lo)
        grid = np.linspace(lo - 0.15 * span, hi + 0.15 * span, 64)
        rows: list[dict[str, Any]] = []
        for cname in class_levels:
            vals = col[lbl_arr == cname]
            if vals.size >= 2 and float(np.std(vals)) > 1e-10:
                try:
                    dens = stats.gaussian_kde(vals)(grid)
                    for o_i, (xv, dv) in enumerate(zip(grid, dens)):
                        rows.append(
                            {"x": float(xv), "d": float(dv), "Class": cname, "Order": o_i}
                        )
                except Exception:
                    pass
        if not rows:
            return (
                alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0], "lbl": [ld_names[col_idx]]}))
                .mark_text(fontSize=12)
                .encode(x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), text=alt.Text("lbl:N"))
                .properties(width=width, height=height)
            )
        return (
            alt.Chart(pl.DataFrame(rows))
            .mark_area(opacity=0.25, line=True, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
                y=alt.Y("d:Q", title=y_title),
                color=alt.Color("Class:N", sort=class_levels, legend=alt.Legend(title=target_name)),
                order=alt.Order("Order:Q"),
            )
            .properties(width=width, height=height)
        )

    if n_ld == 1:
        if show_densities:
            return _kde_panel(0, "LD1", "Density", width=420, height=280)
        df1 = pl.DataFrame({"LD1": ld_scores[:, 0].tolist(), "Class": labels})
        return (
            alt.Chart(df1)
            .mark_circle(size=45, opacity=0.75, clip=True)
            .encode(
                x=alt.X("LD1:Q", title="LD1", scale=alt.Scale(zero=False)),
                y=alt.Y("Class:N", sort=class_levels, title=target_name),
                color=alt.Color("Class:N", sort=class_levels, legend=alt.Legend(title=target_name)),
            )
            .properties(width=420, height=240)
        )

    size = 180 if n_ld <= 3 else 140
    row_charts: list[alt.HConcatChart] = []
    for i in range(n_ld):
        panels: list[alt.Chart] = []
        for j in range(n_ld):
            x_t = ld_names[j] if i == n_ld - 1 else None
            y_t = ld_names[i] if j == 0 else None
            if i == j:
                if show_densities:
                    panels.append(_kde_panel(i, x_t, y_t, width=size, height=size))
                else:
                    panels.append(
                        alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0], "lbl": [ld_names[i]]}))
                        .mark_text(fontSize=12)
                        .encode(
                            x=alt.X("x:Q", axis=None),
                            y=alt.Y("y:Q", axis=None),
                            text=alt.Text("lbl:N"),
                        )
                        .properties(width=size, height=size)
                    )
            else:
                if show_scatter:
                    df_ij = pl.DataFrame(
                        {
                            "x": ld_scores[:, j].tolist(),
                            "y": ld_scores[:, i].tolist(),
                            "Class": labels,
                        }
                    )
                    panels.append(
                        alt.Chart(df_ij)
                        .mark_circle(size=35, opacity=0.75, clip=True)
                        .encode(
                            x=alt.X("x:Q", title=x_t, scale=alt.Scale(zero=False)),
                            y=alt.Y("y:Q", title=y_t, scale=alt.Scale(zero=False)),
                            color=alt.Color(
                                "Class:N",
                                sort=class_levels,
                                legend=alt.Legend(title=target_name),
                            ),
                        )
                        .properties(width=size, height=size)
                    )
                else:
                    panels.append(
                        alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0]}))
                        .mark_point(opacity=0.0)
                        .encode(x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None))
                        .properties(width=size, height=size)
                    )
        row_charts.append(alt.hconcat(*panels))

    return (
        alt.vconcat(*row_charts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
    )


@jasp.analysis("mlClassificationLda")
def ml_classification_lda(
    data: jasp.Dataset, opts: LdaClassificationOptions
) -> jasp.Report:
    """Linear Discriminant Analysis (LDA) Classification."""
    title = "Linear Discriminant Classification"
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [
                jasp.TableColumn(key="lda", label="Linear Discriminants", type="int"),
                jasp.TableColumn(key="method", label="Method", type="string"),
            ],
            min_predictors=1,
            has_validation=False,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=False,
            numeric_predictors_only=True,
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    res = _step_fit_lda_clf(
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        opts.estimation_method,
        seed,
    )

    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    method_label = _LDA_METHOD_LABELS.get(opts.estimation_method, opts.estimation_method)
    report = jasp.Report()
    footnotes = [res["note"]] if res["note"] else []

    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="lda", label="Linear Discriminants", type="int"),
            jasp.TableColumn(key="method", label="Method", type="string"),
        ],
        extra_values={"lda": res["n_ld"], "method": method_label},
        test_acc=test_acc,
        n_train_display=prep.n_train_val,
        footnotes=footnotes,
    )

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        return LinearDiscriminantAnalysis(solver="svd").fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="Linear Discriminant",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={"Linear Discriminants": res["n_ld"], "Method": method_label},
        decision_fit_fn=_fit_2d,
    )

    n_ld = res["n_ld"]
    scalings = res["scalings"]
    means = res["means"]
    priors = res["priors"]

    if opts.coefficients_table:
        cols = [jasp.TableColumn(key="pred_level", label="", type="string")] + [
            jasp.TableColumn(key=f"ld_{d + 1}", label=f"LD{d + 1}", type="number")
            for d in range(n_ld)
        ]
        # Constant offset: - (prior @ means) @ scalings (matching Classic R / SPSS)
        grand_mean = priors @ means
        const_vec = -(grand_mean @ scalings)
        rows: list[dict[str, Any]] = [
            {
                "pred_level": "(Constant)",
                **{f"ld_{d + 1}": _clean_float(const_vec[d]) for d in range(n_ld)},
            }
        ]
        for j, fname in enumerate(prep.predictor_names):
            rows.append(
                {
                    "pred_level": fname,
                    **{f"ld_{d + 1}": _clean_float(scalings[j, d]) for d in range(n_ld)},
                }
            )
        report.table(
            "lda_coefficients",
            title="Linear Discriminant Coefficients",
            columns=cols,
            rows=rows,
        )

    if opts.prior_table:
        clf_lda: LinearDiscriminantAnalysis = res["estimator"]
        class_to_pos = {int(c): i for i, c in enumerate(clf_lda.classes_)}
        post_mean = np.mean(res["test_proba"], axis=0) if res["test_proba"].shape[0] > 0 else priors
        prior_rows = []
        for c_i, cname in enumerate(prep.class_levels):
            pos = class_to_pos.get(c_i)
            prior_rows.append(
                {
                    "class_name": cname,
                    "prior": _clean_float(priors[pos] if (pos is not None and pos < priors.size) else None),
                    "posterior": _clean_float(post_mean[c_i] if c_i < post_mean.size else None),
                }
            )
        report.table(
            "lda_prior_posterior",
            title="Prior and Posterior Class Probabilities",
            columns=[
                jasp.TableColumn(key="class_name", label="", type="string"),
                jasp.TableColumn(key="prior", label="Prior", type="number"),
                jasp.TableColumn(key="posterior", label="Posterior", type="number"),
            ],
            rows=prior_rows,
        )

    if opts.mean_table:
        clf_lda = res["estimator"]
        class_to_pos = {int(c): i for i, c in enumerate(clf_lda.classes_)}
        m_cols = [jasp.TableColumn(key="class_name", label="", type="string")] + [
            jasp.TableColumn(key=f"f_{j}", label=fname, type="number")
            for j, fname in enumerate(prep.predictor_names)
        ]
        m_rows: list[dict[str, Any]] = []
        for c_i, cname in enumerate(prep.class_levels):
            pos = class_to_pos.get(c_i)
            r: dict[str, Any] = {"class_name": cname}
            for j in range(len(prep.predictor_names)):
                r[f"f_{j}"] = _clean_float(
                    means[pos, j] if (pos is not None and pos < means.shape[0]) else None
                )
            m_rows.append(r)
        report.table(
            "lda_class_means",
            title="Class Means in Training Data",
            columns=m_cols,
            rows=m_rows,
        )

    if opts.manova_table:
        manova_rows = _compute_lda_manova(prep.X_all, prep.y_all, prep.predictor_names)
        report.table(
            "lda_manova",
            title="Tests of Equality of Class Means",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string"),
                jasp.TableColumn(key="wilks", label="Wilks' Λ", type="number"),
                jasp.TableColumn(key="f", label="Approx. F", type="number"),
                jasp.TableColumn(key="df1", label="df1", type="number"),
                jasp.TableColumn(key="df2", label="df2", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ],
            rows=manova_rows,
            footnotes=_make_footnotes(["The null hypothesis specifies equal class means."], "manova"),
        )

    if opts.box_test:
        box_row, box_notes = _compute_box_m(prep.X_all, prep.y_all)
        report.table(
            "lda_box_m",
            title="Tests of Equality of Covariance Matrices",
            columns=[
                jasp.TableColumn(key="test", label="", type="string"),
                jasp.TableColumn(key="m", label="M", type="number"),
                jasp.TableColumn(key="chi2", label="χ²", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ],
            rows=[box_row],
            footnotes=_make_footnotes(box_notes, "box"),
        )

    if opts.multicol_table:
        mc_rows = _compute_multicollinearity(prep.X_all, prep.predictor_names)
        report.table(
            "lda_multicollinearity",
            title="Multicollinearity",
            columns=[
                jasp.TableColumn(key="feature", label="Feature", type="string"),
                jasp.TableColumn(key="tolerance", label="Tolerance", type="number"),
                jasp.TableColumn(key="vif", label="VIF", type="number"),
            ],
            rows=mc_rows,
            footnotes=_make_footnotes(
                ["Values of Tolerance < 0.1 or VIF > 10 indicate substantial multicollinearity."],
                "multicol",
            ),
        )

    if opts.multinormal_table:
        mn_rows, mn_notes = _compute_mardia_multinormality(prep.X_all)
        report.table(
            "lda_multinormality",
            title="Tests for Multivariate Normality",
            columns=[
                jasp.TableColumn(key="type", label="", type="string"),
                jasp.TableColumn(key="statistic", label="Statistic", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ],
            rows=mn_rows,
            footnotes=_make_footnotes(mn_notes, "mardia"),
        )

    if opts.matrix_plot and (opts.plot_densities or opts.plot_statistics):
        report.plot(
            "lda_matrix",
            "Linear Discriminant Matrix",
            _plot_lda_matrix(
                res["ld_scores"],
                prep.y_train_val,
                prep.class_levels,
                prep.target_name,
                show_densities=opts.plot_densities,
                show_scatter=opts.plot_statistics,
            ),
        )

    return report


# ---------------------------------------------------------------------------
# 5. Logistic / Multinomial Regression Classification
# ---------------------------------------------------------------------------


_LINK_LABELS: dict[str, str] = {
    "logit": "Logit",
    "probit": "Probit",
    "cauchit": "Cauchit",
    "cloglog": "Cloglog",
    "log": "Log",
}


class LogisticMultinomialClassificationOptions(ClassificationBaseOptions):
    link: str = Field(default="logit", alias="link")
    intercept: bool = Field(default=True, alias="intercept")
    coef_table: bool = Field(default=False, alias="coefTable")
    coef_table_conf_int: bool = Field(default=False, alias="coefTableConfInt")
    coef_table_conf_int_level: float = Field(default=95.0, alias="coefTableConfIntLevel")
    formula: bool = Field(default=False, alias="formula")
    model_optimization: str = Field(default="manual", alias="modelOptimization")
    manual: bool = Field(default=True, alias="manual")


@jasp.step(cache="auto")
def _step_fit_logistic_multinomial_clf(
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    link: str,
    fit_intercept: bool,
    seed: int,
) -> dict[str, Any]:
    if n_classes == 2:
        eff_link = link if link in _LINK_LABELS else "logit"
        clf: Any = BinaryGlmClassifier(
            link=eff_link, fit_intercept=fit_intercept, ridge=1e-6
        ).fit(X_train_val, y_train_val)
        coefs = clf.coef_.copy()
        ses = clf.se_.copy()
        zs = clf.z_.copy()
        ps = clf.p_.copy()
        family = "Binomial"
    else:
        eff_link = "logit"
        family = "Multinomial"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(
                alpha=1e-6,
                fit_intercept=fit_intercept,
                max_iter=1000,
                random_state=seed,
            ).fit(X_train_val, y_train_val)

        # Express multinomial log-odds relative to last class (matching VGAM::vglm baseline)
        n_ref = n_classes - 1
        W_raw = np.asarray(clf.coef_, dtype=np.float64)  # (K, p)
        b_raw = (
            np.asarray(clf.intercept_, dtype=np.float64).ravel()
            if fit_intercept
            else np.zeros(n_classes, dtype=np.float64)
        )
        # Map sklearn classes_ cleanly into 0..K-1 slots
        W_full = np.zeros((n_classes, X_train_val.shape[1]), dtype=np.float64)
        b_full = np.zeros(n_classes, dtype=np.float64)
        for src_i, cls_v in enumerate(clf.classes_):
            ci = int(cls_v)
            if 0 <= ci < n_classes:
                W_full[ci, :] = W_raw[src_i, :]
                b_full[ci] = b_raw[src_i]

        W_rel = W_full[:n_ref, :] - W_full[n_ref : n_ref + 1, :]  # (K-1, p)
        b_rel = b_full[:n_ref] - b_full[n_ref]  # (K-1,)

        if fit_intercept:
            Xd = np.column_stack([np.ones(X_train_val.shape[0], dtype=np.float64), X_train_val])
            B_mat = np.column_stack([b_rel, W_rel])  # (K-1, q)
        else:
            Xd = X_train_val
            B_mat = W_rel  # (K-1, q)

        q = Xd.shape[1]
        _, P_tr = _predict_indices_and_proba(clf, X_train_val, n_classes)

        # Block Fisher information matrix H of shape ((K-1)*q, (K-1)*q)
        H = np.zeros((n_ref * q, n_ref * q), dtype=np.float64)
        for c1 in range(n_ref):
            for c2 in range(c1, n_ref):
                if c1 == c2:
                    w = P_tr[:, c1] * (1.0 - P_tr[:, c1])
                else:
                    w = -P_tr[:, c1] * P_tr[:, c2]
                blk = (Xd.T * w) @ Xd
                H[c1 * q : (c1 + 1) * q, c2 * q : (c2 + 1) * q] = blk
                if c1 != c2:
                    H[c2 * q : (c2 + 1) * q, c1 * q : (c1 + 1) * q] = blk.T
        H += 1e-8 * np.eye(n_ref * q)
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H)
        var = np.maximum(np.diag(cov), 1e-18)
        coefs = B_mat.ravel()  # grouped by class c=0..K-2, then term 0..q-1
        ses = np.sqrt(var)
        zs = np.where(ses > 0, coefs / ses, np.nan)
        ps = 2.0 * stats.norm.sf(np.abs(zs))

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)
    return {
        "estimator": clf,
        "family": family,
        "link": eff_link,
        "coefs": coefs,
        "ses": ses,
        "zs": zs,
        "ps": ps,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationLogisticMultinomial")
def ml_classification_logistic_multinomial(
    data: jasp.Dataset, opts: LogisticMultinomialClassificationOptions
) -> jasp.Report:
    """Logistic (Binary) / Multinomial Regression Classification."""
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            "Logistic / Multinomial Regression Classification",
            [
                jasp.TableColumn(key="family", label="Family", type="string"),
                jasp.TableColumn(key="link", label="Link", type="string"),
            ],
            min_predictors=1,
            has_validation=False,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=False,
            drop_first=True,
        )
    except ValueError as exc:
        return _error_report("Logistic / Multinomial Regression Classification", str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    k = len(prep.class_levels)
    res = _step_fit_logistic_multinomial_clf(
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        k,
        opts.link,
        opts.intercept,
        seed,
    )

    is_binary = k == 2
    title = (
        "Logistic Regression Classification"
        if is_binary
        else "Multinomial Regression Classification"
    )
    family_label = res["family"]
    link_label = _LINK_LABELS.get(res["link"], res["link"].capitalize())
    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()

    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="family", label="Family", type="string"),
            jasp.TableColumn(key="link", label="Link", type="string"),
        ],
        extra_values={"family": family_label, "link": link_label},
        test_acc=test_acc,
        n_train_display=prep.n_train_val,
    )

    eff_link = res["link"]
    fit_int = opts.intercept

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        if np.unique(y2).size == 2:
            return BinaryGlmClassifier(link=eff_link, fit_intercept=fit_int).fit(x2, y2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return LogisticRegression(
                alpha=1e-6, fit_intercept=fit_int, max_iter=500, random_state=seed
            ).fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="Logistic Regression" if is_binary else "Multinomial Regression",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={"Family": family_label, "Link": link_label},
        decision_fit_fn=_fit_2d,
    )

    if opts.coef_table:
        ci_level = coerce_ci_level(opts.coef_table_conf_int_level, 0.95)
        z_crit = float(stats.norm.ppf(0.5 + 0.5 * ci_level))
        term_names = (["(Intercept)"] if opts.intercept else []) + list(
            prep.feature_schema["encoded_feature_names"]
        )
        q = len(term_names)

        cols = [
            jasp.TableColumn(key="var", label="", type="string"),
            jasp.TableColumn(key="estimate", label="Coefficient (β)", type="number"),
            jasp.TableColumn(key="se", label="Standard Error", type="number"),
            jasp.TableColumn(key="z", label="z", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
        if opts.coef_table_conf_int:
            ci_pct = f"{ci_level * 100:.3g}% Confidence Interval"
            cols.append(
                jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ci_pct)
            )
            cols.append(
                jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ci_pct)
            )

        coefs = res["coefs"]
        ses = res["ses"]
        zs = res["zs"]
        ps = res["ps"]
        rows: list[dict[str, Any]] = []
        eq_parts: list[str] = []

        if is_binary:
            for i, tname in enumerate(term_names):
                est = _clean_float(coefs[i])
                se = _clean_float(ses[i])
                r: dict[str, Any] = {
                    "var": tname,
                    "estimate": est,
                    "se": se,
                    "z": _clean_float(zs[i]),
                    "p": _clean_float(ps[i]),
                }
                if opts.coef_table_conf_int:
                    r["lower"] = _clean_float(est - z_crit * se) if (est is not None and se is not None) else None
                    r["upper"] = _clean_float(est + z_crit * se) if (est is not None and se is not None) else None
                rows.append(r)

            if opts.formula:
                rhs = _format_linear_equation(term_names, coefs)
                eq_parts.append(
                    f"{res['link']}(P({prep.target_name} = {prep.class_levels[1]})) = {rhs}"
                )
        else:
            baseline = prep.class_levels[-1]
            for c_i in range(k - 1):
                cname = prep.class_levels[c_i]
                offset = c_i * q
                for t_i, tname in enumerate(term_names):
                    idx = offset + t_i
                    est = _clean_float(coefs[idx])
                    se = _clean_float(ses[idx])
                    r = {
                        "var": f"{tname} : {cname}",
                        "estimate": est,
                        "se": se,
                        "z": _clean_float(zs[idx]),
                        "p": _clean_float(ps[idx]),
                    }
                    if opts.coef_table_conf_int:
                        r["lower"] = _clean_float(est - z_crit * se) if (est is not None and se is not None) else None
                        r["upper"] = _clean_float(est + z_crit * se) if (est is not None and se is not None) else None
                    rows.append(r)
                if opts.formula:
                    rhs = _format_linear_equation(term_names, coefs[offset : offset + q])
                    eq_parts.append(
                        f"log(P({prep.target_name} = {cname}) / P({prep.target_name} = {baseline})) = {rhs}"
                    )

        coef_notes = [
            "The regression coefficients for numeric features are standardized."
            if opts.scale_variables
            else "The regression coefficients are unstandardized."
        ]
        if not is_binary:
            coef_notes.append(f"Reference class: {prep.class_levels[-1]}.")
        if opts.formula and eq_parts:
            coef_notes.append("Regression equation: " + " ; ".join(eq_parts))

        report.table(
            "coef_table",
            title="Regression Coefficients",
            columns=cols,
            rows=rows,
            footnotes=_make_footnotes(coef_notes, "coef"),
        )

    return report


def _format_linear_equation(term_names: list[str], coefs: np.ndarray) -> str:
    parts: list[str] = []
    for i, (tname, val) in enumerate(zip(term_names, coefs)):
        v = float(val) if np.isfinite(val) else 0.0
        if tname == "(Intercept)":
            parts.append(f"{v:.3f}")
        else:
            sign = " - " if v < 0 else (" + " if parts else "")
            parts.append(f"{sign}{abs(v):.3f} × {tname}")
    return "".join(parts) if parts else "0"


# ---------------------------------------------------------------------------
# 6. Naive Bayes Classification
# ---------------------------------------------------------------------------


class NaiveBayesClassificationOptions(ClassificationBaseOptions):
    smoothing_parameter: float = Field(default=0.0, alias="smoothingParameter")
    table_posterior: bool = Field(default=False, alias="tablePosterior")
    model_optimization: str = Field(default="manual", alias="modelOptimization")
    manual: bool = Field(default=True, alias="manual")


@jasp.step(cache="auto")
def _step_fit_naive_bayes_clf(
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    is_categorical: tuple[bool, ...],
    col_groups: tuple[tuple[int, ...], ...],
    smoothing: float,
) -> dict[str, Any]:
    clf = MixedNaiveBayesClassifier(
        is_categorical=list(is_categorical),
        col_groups=[list(g) for g in col_groups],
        smoothing=max(0.0, float(smoothing)),
    ).fit(X_train_val, y_train_val)

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)
    return {
        "estimator": clf,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationNaiveBayes")
def ml_classification_naive_bayes(
    data: jasp.Dataset, opts: NaiveBayesClassificationOptions
) -> jasp.Report:
    """Naive Bayes Classification (mixed Gaussian + Laplace-smoothed Categorical)."""
    title = "Naive Bayes Classification"
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [jasp.TableColumn(key="smoothing", label="Smoothing", type="number")],
            min_predictors=1,
            has_validation=False,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=False,
            drop_first=False,
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    is_cat_tuple = tuple(bool(b) for b in prep.feature_schema["is_categorical"])
    col_groups_tuple = tuple(tuple(int(c) for c in g) for g in prep.feature_schema["feature_col_groups"])

    res = _step_fit_naive_bayes_clf(
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        is_cat_tuple,
        col_groups_tuple,
        max(0.0, float(opts.smoothing_parameter)),
    )

    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()

    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[jasp.TableColumn(key="smoothing", label="Smoothing", type="number")],
        extra_values={"smoothing": _clean_float(max(0.0, float(opts.smoothing_parameter)))},
        test_acc=test_acc,
        n_train_display=prep.n_train_val,
    )

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        return GaussianNB().fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="Naive Bayes",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={"Smoothing": max(0.0, float(opts.smoothing_parameter))},
        decision_fit_fn=_fit_2d,
    )

    if opts.table_posterior:
        clf: MixedNaiveBayesClassifier = res["estimator"]
        sub_rep = jasp.Report()
        class_to_pos = {int(c): i for i, c in enumerate(clf.classes_)}

        for f_idx, (fname, is_cat) in enumerate(
            zip(prep.predictor_names, prep.feature_schema["is_categorical"])
        ):
            if is_cat:
                cat_lvls = prep.feature_schema["categories"].get(fname, [])
                probs = clf.cat_probs_.get(f_idx)
                cols = [jasp.TableColumn(key="level", label="", type="string")] + [
                    jasp.TableColumn(key=f"cat_{l_i}", label=lv, type="number")
                    for l_i, lv in enumerate(cat_lvls)
                ]
                rows: list[dict[str, Any]] = []
                for c_idx, cname in enumerate(prep.class_levels):
                    pos = class_to_pos.get(c_idx)
                    r: dict[str, Any] = {"level": cname}
                    for l_i in range(len(cat_lvls)):
                        r[f"cat_{l_i}"] = (
                            _clean_float(probs[pos, l_i])
                            if (probs is not None and pos is not None and l_i < probs.shape[1])
                            else None
                        )
                    rows.append(r)
                sub_rep.table(
                    f"posterior_feature_{f_idx}",
                    title=f"Feature: {fname}",
                    columns=cols,
                    rows=rows,
                    footnotes=_make_footnotes(
                        ["The table displays the conditional probabilities given the target class."],
                        f"post_{f_idx}",
                    ),
                )
            else:
                means = clf.numeric_means_.get(f_idx)
                stds = clf.numeric_stds_.get(f_idx)
                rows = []
                for c_idx, cname in enumerate(prep.class_levels):
                    pos = class_to_pos.get(c_idx)
                    rows.append(
                        {
                            "level": cname,
                            "mean": _clean_float(means[pos]) if (means is not None and pos is not None) else None,
                            "sd": _clean_float(stds[pos]) if (stds is not None and pos is not None) else None,
                        }
                    )
                sub_rep.table(
                    f"posterior_feature_{f_idx}",
                    title=f"Feature: {fname}",
                    columns=[
                        jasp.TableColumn(key="level", label="", type="string"),
                        jasp.TableColumn(key="mean", label="Mean", type="number"),
                        jasp.TableColumn(key="sd", label="Std. deviation", type="number"),
                    ],
                    rows=rows,
                    footnotes=_make_footnotes(
                        [
                            "The table displays the mean and standard deviation of the feature given the target class."
                        ],
                        f"post_{f_idx}",
                    ),
                )
        report.section("posterior_statistics", "Posterior Statistics", sub_rep.to_document().nodes)

    return report


# ---------------------------------------------------------------------------
# 7. Neural Network Classification
# ---------------------------------------------------------------------------


_NN_ACTFCT_LABELS: dict[str, str] = {
    "linear": "Linear",
    "binary": "Binary",
    "sigmoid": "Logistic Sigmoid",
    "sin": "Sine",
    "cosin": "Cosine",
    "arctan": "Inverse Tangent",
    "tanh": "Hyperbolic Tangent",
    "relu": "ReLU",
    "softplus": "Softplus",
    "softsign": "Softsign",
    "elu": "ELU",
    "lrelu": "Leaky ReLU",
    "silu": "SiLU",
    "mish": "Mish",
    "gaussian": "Gaussian",
    "gelu": "GeLU",
}


def _map_sklearn_activation(actfct: str) -> str:
    a = (actfct or "sigmoid").lower()
    if a == "linear":
        return "identity"
    if a in ("sigmoid", "binary"):
        return "logistic"
    if a in ("tanh", "arctan", "sin", "cosin", "softsign", "gaussian"):
        return "tanh"
    return "relu"


def _eval_activation_curve(actfct: str, x: np.ndarray) -> np.ndarray:
    """Exact mathematical curve for all 16 JASP Neural Network activation functions."""
    a = (actfct or "sigmoid").lower()
    xc = np.clip(x, -40.0, 40.0)
    if a == "linear":
        return x.copy()
    if a == "binary":
        return np.where(x < 0.0, 0.0, 1.0)
    if a == "sigmoid":
        return special.expit(xc)
    if a == "sin":
        return np.sin(x)
    if a == "cosin":
        return np.cos(x)
    if a == "arctan":
        return np.arctan(x)
    if a == "tanh":
        return np.tanh(x)
    if a == "relu":
        return np.maximum(0.0, x)
    if a == "softplus":
        return np.log1p(np.exp(xc))
    if a == "softsign":
        return x / (np.abs(x) + 1.0)
    if a == "elu":
        return np.where(x <= 0.0, np.exp(xc) - 1.0, x)
    if a == "lrelu":
        return np.where(x < 0.0, 0.01 * x, x)
    if a == "silu":
        return x * special.expit(xc)
    if a == "mish":
        return x * np.tanh(np.log1p(np.exp(xc)))
    if a == "gaussian":
        return np.exp(-(x**2))
    if a == "gelu":
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))
    return special.expit(xc)


class NeuralNetworkClassificationOptions(ClassificationBaseOptions):
    predictors: list[str] = jasp.Vars(alias="predictors", min_numeric_levels=1)
    actfct: str = Field(default="sigmoid", alias="actfct")
    algorithm: str = Field(default="rprop+", alias="algorithm")
    learning_rate: float = Field(default=0.05, alias="learningRate")
    loss_function: str = Field(default="sumOfSquares", alias="lossFunction")
    threshold: float = Field(default=1.0, alias="threshold")
    max_training_repetitions: int = Field(default=100000, alias="maxTrainingRepetitions")
    layers: Any = Field(default_factory=lambda: [{"nodes": 1}], alias="layers")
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
    activation_function_plot: bool = Field(default=False, alias="activationFunctionPlot")
    mean_squared_error_plot: bool = Field(default=False, alias="meanSquaredErrorPlot")
    network_graph: bool = Field(default=False, alias="networkGraph")


@jasp.step(cache="auto")
def _step_fit_nn_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    is_manual: bool,
    manual_layers: tuple[int, ...],
    actfct: str,
    algorithm: str,
    learning_rate: float,
    max_reps: int,
    pop_size: int,
    max_gens: int,
    max_layers: int,
    max_nodes: int,
    mutation_rate: float,
    elitism: bool,
    elitism_prop: float,
    seed: int,
) -> dict[str, Any]:
    sk_act = _map_sklearn_activation(actfct)
    lr_init = float(np.clip(learning_rate, 1e-4, 0.5))
    max_iter_final = max(60, min(int(max_reps), 400))

    def _make_mlp(structure: tuple[int, ...], n_fit: int, max_it: int, rs: int) -> MLPClassifier:
        if algorithm == "backprop":
            solver = "sgd"
        elif n_fit <= 400:
            solver = "lbfgs"
        else:
            solver = "adam"
        return MLPClassifier(
            hidden_layer_sizes=structure,
            activation=sk_act,
            solver=solver,
            learning_rate_init=lr_init,
            max_iter=max_it,
            random_state=rs,
        )

    val_acc: float | None = None
    gen_idx = np.array([], dtype=np.float64)
    gen_val_acc = np.array([], dtype=np.float64)
    gen_train_acc = np.array([], dtype=np.float64)
    n_train_disp = int(X_train_val.shape[0])
    n_valid_disp = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if is_manual:
            best_struct = tuple(max(1, int(h)) for h in manual_layers) or (1,)
            clf = _make_mlp(best_struct, X_train_val.shape[0], max_iter_final, seed).fit(
                X_train_val, y_train_val
            )
        else:
            fit_X, fit_y = (X_train, y_train) if X_val.shape[0] > 0 else (X_train_val, y_train_val)
            rng = np.random.default_rng(seed)
            eff_pop = max(4, min(int(pop_size), 10))
            eff_gens = max(1, min(int(max_gens), 5))
            eff_max_l = max(1, min(int(max_layers), 3))
            eff_max_n = max(1, min(int(max_nodes), 10))
            mut_p = coerce_percent_fraction(mutation_rate, 0.10)
            elite_k = max(1, int(round(eff_pop * coerce_percent_fraction(elitism_prop, 0.10)))) if elitism else 0

            def _rand_struct() -> tuple[int, ...]:
                nl = int(rng.integers(1, eff_max_l + 1))
                return tuple(int(rng.integers(1, eff_max_n + 1)) for _ in range(nl))

            population: list[tuple[int, ...]] = [(min(4, eff_max_n),)] + [
                _rand_struct() for _ in range(eff_pop - 1)
            ]
            eval_cache: dict[tuple[int, ...], tuple[float, float]] = {}

            def _eval(struct: tuple[int, ...]) -> tuple[float, float]:
                if struct in eval_cache:
                    return eval_cache[struct]
                m = _make_mlp(struct, fit_X.shape[0], 140, seed).fit(fit_X, fit_y)
                tr_a = float(np.mean(m.predict(fit_X) == fit_y))
                va_a = float(np.mean(m.predict(X_val) == y_val)) if X_val.shape[0] > 0 else tr_a
                eval_cache[struct] = (va_a, tr_a)
                return va_a, tr_a

            gen_v_list: list[float] = []
            gen_t_list: list[float] = []
            best_struct = population[0]
            best_fit = -1.0

            with jasp.progress("Optimizing neural network topology", total=eff_gens) as pb:
                for g in range(eff_gens):
                    jasp.check_cancelled()
                    scored: list[tuple[float, float, tuple[int, ...]]] = []
                    for s in population:
                        jasp.check_cancelled()
                        va, ta = _eval(s)
                        scored.append((va, ta, s))
                        if va > best_fit or (va == best_fit and sum(s) < sum(best_struct)):
                            best_fit = va
                            best_struct = s
                    scored.sort(key=lambda t: (-t[0], sum(t[2])))
                    gen_v_list.append(float(np.mean([t[0] for t in scored])))
                    gen_t_list.append(float(np.mean([t[1] for t in scored])))
                    pb.advance(1)

                    if g == eff_gens - 1:
                        break

                    next_pop: list[tuple[int, ...]] = [t[2] for t in scored[:elite_k]]
                    top_pool = [t[2] for t in scored[: max(2, eff_pop // 2)]]
                    while len(next_pop) < eff_pop:
                        p1 = top_pool[int(rng.integers(0, len(top_pool)))]
                        p2 = top_pool[int(rng.integers(0, len(top_pool)))]
                        child_len = int(rng.choice([len(p1), len(p2)]))
                        child = [
                            int(rng.choice([p1[min(i, len(p1) - 1)], p2[min(i, len(p2) - 1)]]))
                            for i in range(child_len)
                        ]
                        if float(rng.random()) < mut_p:
                            pos = int(rng.integers(0, len(child)))
                            child[pos] = int(rng.integers(1, eff_max_n + 1))
                        next_pop.append(tuple(child))
                    population = next_pop

            gen_idx = np.arange(1, eff_gens + 1, dtype=np.float64)
            gen_val_acc = np.asarray(gen_v_list, dtype=np.float64)
            gen_train_acc = np.asarray(gen_t_list, dtype=np.float64)
            clf = _make_mlp(best_struct, fit_X.shape[0], max_iter_final, seed).fit(fit_X, fit_y)
            val_acc = float(np.mean(clf.predict(X_val) == y_val)) if X_val.shape[0] > 0 else float(best_fit)
            n_train_disp = int(fit_X.shape[0])
            n_valid_disp = int(X_val.shape[0])

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)
    return {
        "estimator": clf,
        "structure": best_struct,
        "val_acc": val_acc,
        "n_train_disp": n_train_disp,
        "n_valid_disp": n_valid_disp,
        "gen_idx": gen_idx,
        "gen_val_acc": gen_val_acc,
        "gen_train_acc": gen_train_acc,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationNeuralNetwork")
def ml_classification_neural_network(
    data: jasp.Dataset, opts: NeuralNetworkClassificationOptions
) -> jasp.Report:
    """Feedforward Neural Network Classification."""
    title = "Neural Network Classification"
    is_manual = _is_manual_mode(opts)
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [
                jasp.TableColumn(key="layers", label="Hidden Layers", type="int"),
                jasp.TableColumn(key="nodes", label="Nodes", type="int"),
            ],
            min_predictors=1,
            has_validation=not is_manual,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=(not is_manual),
            numeric_predictors_only=True,
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    manual_layers = tuple(coerce_layers(opts.layers))
    res = _step_fit_nn_clf(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        is_manual,
        manual_layers,
        opts.actfct,
        opts.algorithm,
        opts.learning_rate,
        opts.max_training_repetitions,
        opts.population_size,
        opts.max_generations,
        opts.max_layers,
        opts.max_nodes,
        opts.mutation_rate,
        opts.elitism,
        opts.elitism_proportion,
        seed,
    )

    structure: tuple[int, ...] = res["structure"]
    clf: MLPClassifier = res["estimator"]
    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()
    act_label = _NN_ACTFCT_LABELS.get(opts.actfct, opts.actfct)
    sk_act = _map_sklearn_activation(opts.actfct)
    notes: list[str] = []
    if not is_manual:
        notes.append("The network topology is optimized with respect to validation set accuracy.")
    if opts.actfct.lower() not in ("linear", "sigmoid", "tanh", "relu"):
        notes.append(
            f"Requested activation '{act_label}' is approximated using scikit-learn's '{sk_act}' "
            "hidden-layer activation during training."
        )

    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="layers", label="Hidden Layers", type="int"),
            jasp.TableColumn(key="nodes", label="Nodes", type="int"),
        ],
        extra_values={"layers": len(structure), "nodes": int(sum(structure))},
        test_acc=test_acc,
        valid_acc=res["val_acc"],
        n_train_display=res["n_train_disp"],
        n_valid_display=res["n_valid_disp"],
        footnotes=notes,
    )

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return MLPClassifier(
                hidden_layer_sizes=structure,
                activation=sk_act,
                solver="lbfgs" if x2.shape[0] <= 400 else "adam",
                max_iter=150,
                random_state=seed,
            ).fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=clf,
        method="Neural Network",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={
            "Hidden Layers": len(structure),
            "Nodes": int(sum(structure)),
            "Activation": act_label,
        },
        decision_fit_fn=_fit_2d,
    )

    n_out = clf.coefs_[-1].shape[1]
    output_names = (
        [prep.class_levels[1]] if (n_out == 1 and len(prep.class_levels) >= 2) else list(prep.class_levels[:n_out])
    )

    if opts.coefficients_table:
        weight_rows: list[dict[str, Any]] = []
        n_layers_total = len(clf.coefs_)
        for l_idx, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
            src_layer = "input" if l_idx == 0 else str(l_idx)
            dst_layer = "output" if l_idx == n_layers_total - 1 else str(l_idx + 1)
            src_names = (
                list(prep.predictor_names)
                if l_idx == 0
                else [f"Hidden {k_i + 1}" for k_i in range(W.shape[0])]
            )
            dst_names = (
                output_names
                if l_idx == n_layers_total - 1
                else [f"Hidden {k_i + 1}" for k_i in range(W.shape[1])]
            )
            for j, dname in enumerate(dst_names):
                weight_rows.append(
                    {
                        "from_node": "Intercept",
                        "from_layer": "",
                        "separator": "→",
                        "to_node": dname,
                        "to_layer": dst_layer,
                        "value": _clean_float(b[j]),
                    }
                )
                for i, sname in enumerate(src_names):
                    weight_rows.append(
                        {
                            "from_node": sname,
                            "from_layer": src_layer,
                            "separator": "→",
                            "to_node": dname,
                            "to_layer": dst_layer,
                            "value": _clean_float(W[i, j]),
                        }
                    )
        report.table(
            "network_weights",
            title="Network Weights",
            columns=[
                jasp.TableColumn(key="from_node", label="Node", type="string"),
                jasp.TableColumn(key="from_layer", label="Layer", type="string"),
                jasp.TableColumn(key="separator", label="", type="string"),
                jasp.TableColumn(key="to_node", label="Node", type="string"),
                jasp.TableColumn(key="to_layer", label="Layer", type="string"),
                jasp.TableColumn(key="value", label="Weight", type="number"),
            ],
            rows=weight_rows[:400],
            footnotes=_make_footnotes(
                [
                    f"The weights are input for the {act_label.lower()} activation function."
                    + (
                        f" Showing first 400 of {len(weight_rows)} weights."
                        if len(weight_rows) > 400
                        else ""
                    )
                ],
                "nn_weights",
            ),
        )

    if opts.activation_function_plot:
        xs = np.linspace(-6.0, 6.0, 121)
        ys = _eval_activation_curve(opts.actfct, xs)
        report.plot(
            "activation_function",
            f"{act_label} Activation Function",
            plot_line_curve(
                {act_label: (xs, ys)},
                x_title="Input",
                y_title="Output",
                show_legend=False,
            ),
        )

    if opts.mean_squared_error_plot and not is_manual and res["gen_idx"].size > 0:
        report.plot(
            "nn_optim_plot",
            "Classification Accuracy Plot",
            plot_line_curve(
                {
                    "Validation set": (res["gen_idx"], res["gen_val_acc"]),
                    "Training set": (res["gen_idx"], res["gen_train_acc"]),
                },
                x_title="Generation",
                y_title="Classification Accuracy",
                legend_title="Set",
                show_points=True,
            ),
        )

    if opts.network_graph:
        report.plot(
            "network_graph",
            "Network Structure Plot",
            plot_neural_network(clf.coefs_, prep.predictor_names, output_names),
        )

    return report


# ---------------------------------------------------------------------------
# 8. Random Forest Classification
# ---------------------------------------------------------------------------


class RandomForestClassificationOptions(ClassificationBaseOptions):
    bagging_fraction: float = Field(default=50.0, alias="baggingFraction")
    no_of_predictors: str = Field(default="auto", alias="noOfPredictors")
    number_of_predictors: int = Field(default=1, alias="numberOfPredictors")
    no_of_trees: int = Field(default=100, alias="noOfTrees")
    max_trees: int = Field(default=100, alias="maxTrees")
    trees_vs_model_error_plot: bool = Field(default=False, alias="treesVsModelErrorPlot")
    accuracy_decrease_plot: bool = Field(default=False, alias="accuracyDecreasePlot")
    purity_increase_plot: bool = Field(default=False, alias="purityIncreasePlot")


@jasp.step(cache="auto")
def _step_fit_rf_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    col_groups: tuple[tuple[int, ...], ...],
    is_manual: bool,
    no_of_trees: int,
    max_trees: int,
    no_of_predictors: str,
    number_of_predictors: int,
    bagging_fraction: float,
    seed: int,
) -> dict[str, Any]:
    p_enc = max(1, X_train_val.shape[1])
    if no_of_predictors == "manual" and int(number_of_predictors) >= 1:
        mtry = min(int(number_of_predictors), p_enc)
    else:
        mtry = max(1, int(np.floor(np.sqrt(p_enc))))
    bag_eff = float(np.clip(bagging_fraction, 0.1, 0.95))

    def _fit_sweep(
        X_f: np.ndarray,
        y_f: np.ndarray,
        X_v: np.ndarray,
        y_v: np.ndarray,
        target_t: int,
    ) -> tuple[RandomForestClassifier, np.ndarray, np.ndarray, np.ndarray | None]:
        t_cap = max(1, int(target_t))
        if t_cap <= 25:
            steps = np.arange(1, t_cap + 1, dtype=np.int64)
        else:
            steps = np.unique(np.round(np.linspace(1, t_cap, 25)).astype(np.int64))
        oob_curve = np.zeros(steps.size, dtype=np.float64)
        val_curve = np.zeros(steps.size, dtype=np.float64) if X_v.shape[0] > 0 else None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rf = RandomForestClassifier(
                n_estimators=int(steps[0]),
                max_features=mtry,
                max_samples=bag_eff,
                bootstrap=True,
                oob_score=True,
                warm_start=True,
                random_state=seed,
            )
            for idx, n_t in enumerate(steps):
                jasp.check_cancelled()
                rf.set_params(n_estimators=int(n_t))
                rf.fit(X_f, y_f)
                oob_curve[idx] = float(getattr(rf, "oob_score_", np.nan))
                if val_curve is not None:
                    val_curve[idx] = float(np.mean(rf.predict(X_v) == y_v))
        rf.set_params(warm_start=False)
        return rf, steps, oob_curve, val_curve

    val_acc: float | None = None
    n_train_disp = int(X_train_val.shape[0])
    n_valid_disp = 0

    if is_manual:
        best_trees = max(1, int(no_of_trees))
        clf, tree_steps, oob_curve, val_curve = _fit_sweep(
            X_train_val, y_train_val, np.zeros((0, p_enc)), np.array([], dtype=np.int64), best_trees
        )
        oob_acc = float(getattr(clf, "oob_score_", np.nan))
    else:
        fit_X, fit_y = (X_train, y_train) if X_val.shape[0] > 0 else (X_train_val, y_train_val)
        max_t = max(2, int(max_trees))
        rf_full, tree_steps, oob_curve, val_curve = _fit_sweep(
            fit_X, fit_y, X_val, y_val, max_t
        )
        score_arr = val_curve if val_curve is not None else np.nan_to_num(oob_curve, nan=-1.0)
        best_i = int(np.argmax(score_arr))
        best_trees = int(tree_steps[best_i])
        if best_trees == max_t:
            clf = rf_full
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = RandomForestClassifier(
                    n_estimators=best_trees,
                    max_features=mtry,
                    max_samples=bag_eff,
                    bootstrap=True,
                    oob_score=True,
                    random_state=seed,
                ).fit(fit_X, fit_y)
        oob_acc = float(getattr(clf, "oob_score_", np.nan))
        val_acc = (
            float(np.mean(clf.predict(X_val) == y_val))
            if X_val.shape[0] > 0
            else float(score_arr[best_i])
        )
        n_train_disp = int(fit_X.shape[0])
        n_valid_disp = int(X_val.shape[0])

    # Node purity & fast permutation accuracy decrease per raw feature group
    purity_raw = _aggregate_by_feature_groups(
        np.asarray(clf.feature_importances_, dtype=np.float64),
        [list(g) for g in col_groups],
    )
    eval_X, eval_y = (X_val, y_val) if X_val.shape[0] >= 5 else (X_test, np.array([], dtype=np.int64))
    # Use training set if no validation set so we never leak test labels into model plots
    if eval_y.size == 0:
        eval_X, eval_y = (X_train_val, y_train_val)
    base_acc = float(np.mean(clf.predict(eval_X) == eval_y))
    rng = np.random.default_rng(seed)
    acc_dec = np.zeros(len(col_groups), dtype=np.float64)
    n_perm = 8
    for f_i, grp in enumerate(col_groups):
        if not grp:
            continue
        drops = np.empty(n_perm, dtype=np.float64)
        for b in range(n_perm):
            Xp = eval_X.copy()
            perm = rng.permutation(eval_X.shape[0])
            for c_idx in grp:
                Xp[:, c_idx] = Xp[perm, c_idx]
            drops[b] = base_acc - float(np.mean(clf.predict(Xp) == eval_y))
        acc_dec[f_i] = float(np.mean(drops))

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)
    return {
        "estimator": clf,
        "best_trees": best_trees,
        "mtry": mtry,
        "oob_acc": oob_acc,
        "val_acc": val_acc,
        "n_train_disp": n_train_disp,
        "n_valid_disp": n_valid_disp,
        "tree_steps": tree_steps,
        "oob_curve": oob_curve,
        "val_curve": val_curve,
        "purity_increase": purity_raw,
        "accuracy_decrease": acc_dec,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationRandomForest")
def ml_classification_random_forest(
    data: jasp.Dataset, opts: RandomForestClassificationOptions
) -> jasp.Report:
    """Random Forest Classification."""
    title = "Random Forest Classification"
    is_manual = _is_manual_mode(opts)
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [
                jasp.TableColumn(key="trees", label="Trees", type="int"),
                jasp.TableColumn(key="preds", label="Features per split", type="int"),
            ],
            min_predictors=1,
            has_validation=not is_manual,
            after_columns=[jasp.TableColumn(key="oob", label="OOB Accuracy", type="number")],
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=(not is_manual),
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    bag_frac = coerce_percent_fraction(opts.bagging_fraction, 0.50)
    col_groups = tuple(tuple(int(c) for c in g) for g in prep.feature_schema["feature_col_groups"])

    res = _step_fit_rf_clf(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        col_groups,
        is_manual,
        opts.no_of_trees,
        opts.max_trees,
        opts.no_of_predictors,
        opts.number_of_predictors,
        bag_frac,
        seed,
    )

    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()
    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="trees", label="Trees", type="int"),
            jasp.TableColumn(key="preds", label="Features per split", type="int"),
        ],
        extra_values={"trees": res["best_trees"], "preds": res["mtry"]},
        test_acc=test_acc,
        valid_acc=res["val_acc"],
        n_train_display=res["n_train_disp"],
        n_valid_display=res["n_valid_disp"],
        after_columns=[jasp.TableColumn(key="oob", label="OOB Accuracy", type="number")],
        after_values={"oob": _clean_float(res["oob_acc"])},
        footnotes=(
            ["The number of trees is optimized with respect to validation/out-of-bag classification accuracy."]
            if not is_manual
            else []
        ),
    )

    best_trees = res["best_trees"]
    mtry = res["mtry"]

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        return RandomForestClassifier(
            n_estimators=min(best_trees, 80),
            max_features=min(mtry, x2.shape[1]),
            max_samples=float(np.clip(bag_frac, 0.2, 0.95)),
            random_state=seed,
        ).fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="Random Forest",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={"Trees": best_trees, "Features per split": mtry},
        decision_fit_fn=_fit_2d,
    )

    if opts.trees_vs_model_error_plot:
        xs = res["tree_steps"].astype(np.float64)
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "Training (OOB)": (xs, res["oob_curve"])
        }
        if res["val_curve"] is not None:
            series["Validation set"] = (xs, res["val_curve"])
        report.plot(
            "oob_accuracy",
            "Out-of-bag Classification Accuracy Plot",
            plot_line_curve(
                series,
                x_title="Number of Trees",
                y_title="Out-of-bag Classification Accuracy",
                legend_title="Set",
                optimal_x=float(best_trees) if not is_manual else None,
                optimal_label=f"Optimal Trees = {best_trees}",
            ),
        )

    if opts.accuracy_decrease_plot:
        report.plot(
            "accuracy_decrease",
            "Mean Decrease in Accuracy",
            plot_bar_importance(
                prep.predictor_names,
                res["accuracy_decrease"],
                x_title="Mean Decrease in Accuracy",
            ),
        )

    if opts.purity_increase_plot:
        report.plot(
            "purity_increase",
            "Total Increase in Node Purity",
            plot_bar_importance(
                prep.predictor_names,
                res["purity_increase"],
                x_title="Total Increase in Node Purity",
            ),
        )

    return report


# ---------------------------------------------------------------------------
# 9. Support Vector Machine (SVM) Classification
# ---------------------------------------------------------------------------


_SVM_KERNEL_MAP: dict[str, str] = {
    "linear": "linear",
    "radial": "rbf",
    "polynomial": "poly",
    "sigmoid": "sigmoid",
}


class SvmClassificationOptions(ClassificationBaseOptions):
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


@jasp.step(cache="auto")
def _step_fit_svm_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    X_all: np.ndarray,
    n_classes: int,
    is_manual: bool,
    kernel_name: str,
    cost_manual: float,
    max_cost: float,
    degree: float,
    gamma: float,
    coef0: float,
    tol: float,
    seed: int,
) -> dict[str, Any]:
    sk_kernel = _SVM_KERNEL_MAP.get(kernel_name, "linear")
    deg_eff = max(1, int(round(degree)))
    gamma_eff: Any = max(1e-6, float(gamma)) if sk_kernel != "linear" else "scale"
    tol_eff = max(1e-6, float(tol))

    def _fit_svc(X_f: np.ndarray, y_f: np.ndarray, c_val: float, want_proba: bool) -> SVC:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if want_proba:
                try:
                    return SVC(
                        C=max(1e-4, float(c_val)),
                        kernel=sk_kernel,
                        degree=deg_eff,
                        gamma=gamma_eff,
                        coef0=float(coef0),
                        tol=tol_eff,
                        probability=True,
                        random_state=seed,
                    ).fit(X_f, y_f)
                except ValueError:
                    pass
            return SVC(
                C=max(1e-4, float(c_val)),
                kernel=sk_kernel,
                degree=deg_eff,
                gamma=gamma_eff,
                coef0=float(coef0),
                tol=tol_eff,
                random_state=seed,
            ).fit(X_f, y_f)

    val_acc: float | None = None
    cost_grid = np.array([], dtype=np.float64)
    val_accs = np.array([], dtype=np.float64)
    train_accs = np.array([], dtype=np.float64)
    n_train_disp = int(X_train_val.shape[0])
    n_valid_disp = 0

    if is_manual:
        best_cost = max(1e-4, float(cost_manual))
        clf = _fit_svc(X_train_val, y_train_val, best_cost, want_proba=True)
    else:
        fit_X, fit_y = (X_train, y_train) if X_val.shape[0] > 0 else (X_train_val, y_train_val)
        hi = max(0.05, float(max_cost))
        cost_grid = np.linspace(0.05, hi, 25)
        val_accs = np.zeros(cost_grid.size, dtype=np.float64)
        train_accs = np.zeros(cost_grid.size, dtype=np.float64)
        for i, c_v in enumerate(cost_grid):
            jasp.check_cancelled()
            m = _fit_svc(fit_X, fit_y, float(c_v), want_proba=False)
            train_accs[i] = float(np.mean(m.predict(fit_X) == fit_y))
            if X_val.shape[0] > 0:
                val_accs[i] = float(np.mean(m.predict(X_val) == y_val))
            else:
                val_accs[i] = train_accs[i]
        best_i = int(np.argmax(val_accs))
        best_cost = float(cost_grid[best_i])
        val_acc = float(val_accs[best_i])
        clf = _fit_svc(fit_X, fit_y, best_cost, want_proba=True)
        n_train_disp = int(fit_X.shape[0])
        n_valid_disp = int(X_val.shape[0])

    test_pred_idx, test_proba = _predict_indices_and_proba(clf, X_test, n_classes)
    all_pred_idx, all_proba = _predict_indices_and_proba(clf, X_all, n_classes)
    return {
        "estimator": clf,
        "best_cost": best_cost,
        "n_sv": int(clf.support_.size),
        "val_acc": val_acc,
        "n_train_disp": n_train_disp,
        "n_valid_disp": n_valid_disp,
        "cost_grid": cost_grid,
        "val_accs": val_accs,
        "train_accs": train_accs,
        "test_pred_idx": test_pred_idx,
        "test_proba": test_proba,
        "all_pred_idx": all_pred_idx,
        "all_proba": all_proba,
    }


@jasp.analysis("mlClassificationSvm")
def ml_classification_svm(
    data: jasp.Dataset, opts: SvmClassificationOptions
) -> jasp.Report:
    """Support Vector Machine (SVM) Classification."""
    title = "Support Vector Machine Classification"
    is_manual = _is_manual_mode(opts)
    if not _ready_check(opts, min_predictors=1):
        return _empty_summary_report(
            title,
            [
                jasp.TableColumn(key="cost", label="Violation cost", type="number"),
                jasp.TableColumn(key="vectors", label="Support Vectors", type="int"),
            ],
            min_predictors=1,
            has_validation=not is_manual,
        )

    try:
        prep = prepare_supervised_data(
            data,
            opts,
            task="classification",
            uses_validation_split=(not is_manual),
        )
    except ValueError as exc:
        return _error_report(title, str(exc))

    seed = effective_seed(opts.set_seed, opts.seed)
    res = _step_fit_svm_clf(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        prep.X_train_val,
        prep.y_train_val,
        prep.X_test,
        prep.X_all,
        len(prep.class_levels),
        is_manual,
        opts.weights,
        opts.cost,
        opts.max_cost,
        opts.degree,
        opts.gamma,
        opts.complexity_parameter,
        opts.tolerance,
        seed,
    )

    test_acc = float(np.mean(res["test_pred_idx"] == prep.y_test))
    report = jasp.Report()
    _add_classification_summary_table(
        report,
        title,
        prep=prep,
        extra_columns=[
            jasp.TableColumn(key="cost", label="Violation cost", type="number"),
            jasp.TableColumn(key="vectors", label="Support Vectors", type="int"),
        ],
        extra_values={
            "cost": _clean_float(res["best_cost"]),
            "vectors": int(res["n_sv"]),
        },
        test_acc=test_acc,
        valid_acc=res["val_acc"],
        n_train_display=res["n_train_disp"],
        n_valid_display=res["n_valid_disp"],
        footnotes=(
            ["The violation cost is optimized with respect to validation set accuracy."]
            if not is_manual
            else []
        ),
    )

    best_cost = res["best_cost"]
    sk_kernel = _SVM_KERNEL_MAP.get(opts.weights, "linear")
    deg_eff = max(1, int(round(opts.degree)))
    gamma_eff: Any = max(1e-6, float(opts.gamma)) if sk_kernel != "linear" else "scale"

    def _fit_2d(x2: np.ndarray, y2: np.ndarray) -> Any:
        return SVC(
            C=best_cost,
            kernel=sk_kernel,
            degree=deg_eff,
            gamma=gamma_eff,
            coef0=float(opts.complexity_parameter),
            tol=max(1e-6, float(opts.tolerance)),
            random_state=seed,
        ).fit(x2, y2)

    add_classification_common_outputs(
        report,
        prep,
        opts,
        estimator=res["estimator"],
        method="Support Vector Machine",
        test_pred_idx=res["test_pred_idx"],
        test_proba=res["test_proba"],
        all_pred_idx=res["all_pred_idx"],
        all_proba=res["all_proba"],
        hyperparameters={
            "Violation cost": best_cost,
            "Kernel": opts.weights,
            "Support Vectors": res["n_sv"],
        },
        decision_fit_fn=_fit_2d,
    )

    if opts.support_vectors_table:
        clf: SVC = res["estimator"]
        enc_names = prep.feature_schema["encoded_feature_names"]
        fit_indices = (
            prep.train_idx if (not is_manual and prep.val_idx.size > 0) else prep.train_val_idx
        )
        sv_order = np.argsort(clf.support_)
        sv_indices = clf.support_[sv_order]
        sv_coords = clf.support_vectors_[sv_order]

        cols = [jasp.TableColumn(key="row", label="Row", type="int")] + [
            jasp.TableColumn(key=f"f_{j}", label=fname, type="number")
            for j, fname in enumerate(enc_names)
        ]
        sv_rows: list[dict[str, Any]] = []
        max_show = 200
        for idx_i, sv_i in enumerate(sv_indices[:max_show]):
            orig_row = (
                int(prep.complete_base_row_ids[fit_indices[int(sv_i)]]) + 1
                if int(sv_i) < fit_indices.size
                else int(sv_i) + 1
            )
            r: dict[str, Any] = {"row": orig_row}
            for j in range(len(enc_names)):
                r[f"f_{j}"] = _clean_float(sv_coords[idx_i, j])
            sv_rows.append(r)
        sv_notes: list[str] = []
        if sv_indices.size > max_show:
            sv_notes.append(f"Showing first {max_show} of {sv_indices.size} support vectors.")
        report.table(
            "support_vectors",
            title="Support Vectors",
            columns=cols,
            rows=sv_rows,
            footnotes=_make_footnotes(sv_notes, "sv"),
        )

    if opts.optim_plot and not is_manual and res["cost_grid"].size > 0:
        report.plot(
            "optim_plot",
            "Classification Accuracy Plot",
            plot_line_curve(
                {
                    "Validation set": (res["cost_grid"], res["val_accs"]),
                    "Training set": (res["cost_grid"], res["train_accs"]),
                },
                x_title="Cost of Constraints Violation",
                y_title="Classification Accuracy",
                legend_title="Set",
                optimal_x=best_cost,
                optimal_label=f"Optimal Cost = {best_cost:.3g}",
            ),
        )

    return report


__all__ = [
    "BinaryGlmClassifier",
    "KnnKernelWeights",
    "MixedNaiveBayesClassifier",
    "ml_classification_boosting",
    "ml_classification_decision_tree",
    "ml_classification_knn",
    "ml_classification_lda",
    "ml_classification_logistic_multinomial",
    "ml_classification_naive_bayes",
    "ml_classification_neural_network",
    "ml_classification_random_forest",
    "ml_classification_svm",
]
