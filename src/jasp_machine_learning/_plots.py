"""Theme-free Vega-Lite v6 plot builders for NEO JASP Machine Learning."""

from __future__ import annotations

import math
from typing import Any, Callable

import altair as alt
import numpy as np
import polars as pl
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
from sklearn.neighbors import KNeighborsClassifier

from jasp_graphs import fft_gaussian_kde
from jasp_stats import safe_mean_and_std, safe_std

alt.data_transformers.disable_max_rows()


def plot_data_split(n_train: int, n_val: int, n_test: int) -> alt.Chart:
    """Horizontal stacked/grouped summary bar of Training / Validation / Test counts."""
    segments: list[dict[str, Any]] = []
    total = max(1, n_train + n_val + n_test)
    if n_train > 0:
        segments.append({"Split": "Training", "Count": int(n_train), "Proportion": n_train / total, "Order": 0})
    if n_val > 0:
        segments.append({"Split": "Validation", "Count": int(n_val), "Proportion": n_val / total, "Order": 1})
    if n_test > 0:
        segments.append({"Split": "Test", "Count": int(n_test), "Proportion": n_test / total, "Order": 2})

    df = pl.DataFrame(segments)
    order = [s["Split"] for s in segments]
    chart = (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("Count:Q", title="Observations"),
            y=alt.Y("Split:N", sort=order, title=None),
            color=alt.Color("Split:N", sort=order, legend=alt.Legend(title="Data Split")),
            tooltip=[
                alt.Tooltip("Split:N"),
                alt.Tooltip("Count:Q", format="d"),
                alt.Tooltip("Proportion:Q", format=".1%"),
            ],
        )
        .properties(width=380, height=130)
    )
    return chart


def plot_predicted_vs_observed(
    obs: np.ndarray,
    pred: np.ndarray,
    *,
    row_ids: list[int] | None = None,
    target_name: str = "Target",
) -> alt.LayerChart:
    """Observed vs. Predicted scatter plot with 45-degree identity reference line."""
    obs_a = np.asarray(obs, dtype=np.float64).ravel()
    pred_a = np.asarray(pred, dtype=np.float64).ravel()
    valid = np.isfinite(obs_a) & np.isfinite(pred_a)
    obs_v = obs_a[valid]
    pred_v = pred_a[valid]

    data_dict: dict[str, Any] = {
        "Observed": obs_v.tolist(),
        "Predicted": pred_v.tolist(),
    }
    if row_ids is not None and len(row_ids) == obs_a.size:
        data_dict["_row_id"] = [int(row_ids[i]) for i in np.flatnonzero(valid)]
    df = pl.DataFrame(data_dict)

    lo = float(min(np.min(obs_v), np.min(pred_v))) if obs_v.size else 0.0
    hi = float(max(np.max(obs_v), np.max(pred_v))) if obs_v.size else 1.0
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.04 * (hi - lo)
    ref_df = pl.DataFrame({"Observed": [lo - pad, hi + pad], "Predicted": [lo - pad, hi + pad]})

    x_title = f"Observed {target_name}"
    y_title = f"Predicted {target_name}"

    pts = (
        alt.Chart(df)
        .mark_circle(size=48, opacity=0.75, clip=True)
        .encode(
            x=alt.X("Observed:Q", title=x_title, scale=alt.Scale(zero=False)),
            y=alt.Y("Predicted:Q", title=y_title, scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Observed:Q", format=".4f"),
                alt.Tooltip("Predicted:Q", format=".4f"),
            ],
        )
    )
    diag = (
        alt.Chart(ref_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("Observed:Q", title=x_title),
            y=alt.Y("Predicted:Q", title=y_title),
        )
    )
    return alt.layer(diag, pts).properties(width=400, height=320)


def plot_roc_curves(
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    *,
    target_name: str = "Class",
) -> alt.LayerChart:
    """Multi-class one-vs-rest ROC curves with AUC legend and chance diagonal."""
    rows: list[dict[str, Any]] = []
    label_order: list[str] = []
    for cname, (fpr, tpr, auc_val) in roc_data.items():
        lbl = f"{cname} (AUC = {auc_val:.3f})"
        label_order.append(lbl)
        for idx, (x, y) in enumerate(zip(fpr, tpr)):
            rows.append({"FPR": float(x), "TPR": float(y), "Series": lbl, "Order": idx})

    df = pl.DataFrame(rows)
    diag_df = pl.DataFrame({"FPR": [0.0, 1.0], "TPR": [0.0, 1.0]})

    diag = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.6, clip=True)
        .encode(
            x=alt.X("FPR:Q", title="False Positive Rate", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("TPR:Q", title="True Positive Rate", scale=alt.Scale(domain=[0, 1])),
        )
    )
    curves = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("FPR:Q", title="False Positive Rate", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("TPR:Q", title="True Positive Rate", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Series:N",
                sort=label_order,
                legend=alt.Legend(title=target_name),
            ),
            order=alt.Order("Order:Q"),
            tooltip=[
                alt.Tooltip("Series:N", title="Class"),
                alt.Tooltip("FPR:Q", format=".3f"),
                alt.Tooltip("TPR:Q", format=".3f"),
            ],
        )
    )
    return (
        alt.layer(diag, curves)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=420, height=340)
    )


def plot_andrews_curves(
    X: np.ndarray,
    y_labels: list[str],
    *,
    class_levels: list[str],
    target_name: str = "Class",
    max_obs: int = 60,
    n_pts: int = 49,
    seed: int = 42,
) -> alt.Chart:
    """Andrews Fourier curve plot matching Classic JASP (`andrewsplot`) & NEO R NG across `[-pi, pi]`.

    Uses the Classic JASP / `andrewsplot` cosine-first Fourier basis:
      f(t) = x_1 + x_2 cos(t) + x_3 sin(t) + x_4 cos(2t) + x_5 sin(2t) + ...
    Stratifies sampling across classes while keeping total rows <= 2,950 (< 3,000 Arrow sidecar threshold).
    """
    n, p = X.shape
    n_pts_eff = max(16, int(n_pts))
    max_obs_eff = min(max(1, int(max_obs)), max(1, 2950 // n_pts_eff))

    if n <= max_obs_eff:
        idx = np.arange(n, dtype=np.int64)
    else:
        rng = np.random.default_rng(int(seed))
        y_arr = np.asarray(y_labels, dtype=object)
        present = [c for c in class_levels if np.any(y_arr == c)]
        if not present:
            present = list(dict.fromkeys(y_labels))
        counts = np.array([int(np.sum(y_arr == c)) for c in present], dtype=np.int64)
        alloc = np.maximum(1, np.round(max_obs_eff * counts / max(1, int(np.sum(counts)))).astype(np.int64))
        while int(np.sum(alloc)) > max_obs_eff:
            big = int(np.argmax(alloc))
            if alloc[big] <= 1:
                break
            alloc[big] -= 1
        while int(np.sum(alloc)) < max_obs_eff:
            room = counts - alloc
            if int(np.max(room)) <= 0:
                break
            alloc[int(np.argmax(room))] += 1
        picks: list[int] = []
        for cls, k_pick in zip(present, alloc):
            pool = np.flatnonzero(y_arr == cls)
            k_eff = min(int(pool.size), int(k_pick))
            if k_eff > 0:
                chosen = rng.choice(pool, size=k_eff, replace=False)
                picks.extend(int(i) for i in chosen)
        idx = np.sort(np.asarray(picks, dtype=np.int64))

    t_grid = np.linspace(-np.pi, np.pi, n_pts_eff)
    # Classic JASP / R NG `andrewsplot` Fourier basis matrix: shape (p, n_pts_eff)
    # f(t) = x_1 + x_2 cos(t) + x_3 sin(t) + x_4 cos(2t) + x_5 sin(2t) + ...
    basis = np.zeros((p, t_grid.size), dtype=np.float64)
    if p >= 1:
        basis[0, :] = 1.0
    for j in range(1, p):
        freq = (j + 1) // 2
        if j % 2 == 1:
            basis[j, :] = np.cos(freq * t_grid)
        else:
            basis[j, :] = np.sin(freq * t_grid)

    X_sub = np.nan_to_num(X[idx], nan=0.0)
    curves = X_sub @ basis  # (m, n_pts_eff)

    rows: list[dict[str, Any]] = []
    for k_i, obs_i in enumerate(idx):
        cls = y_labels[int(obs_i)]
        for t_j, tv in enumerate(t_grid):
            rows.append(
                {
                    "t": float(tv),
                    "f_t": float(curves[k_i, t_j]),
                    "Class": cls,
                    "ObsId": int(obs_i),
                }
            )
    df = pl.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_line(opacity=0.55, strokeWidth=1.25, clip=True)
        .encode(
            x=alt.X("t:Q", title="t", scale=alt.Scale(domain=[-float(np.pi), float(np.pi)])),
            y=alt.Y("f_t:Q", title="f(t)"),
            color=alt.Color(
                "Class:N",
                sort=class_levels,
                scale=alt.Scale(domain=class_levels),
                legend=alt.Legend(title=target_name, symbolOpacity=1.0),
            ),
            detail=alt.Detail("ObsId:N"),
            order=alt.Order("t:Q"),
            tooltip=[
                alt.Tooltip("Class:N", title=target_name),
                alt.Tooltip("t:Q", format=".2f"),
                alt.Tooltip("f_t:Q", title="f(t)", format=".3f"),
            ],
        )
        .properties(width=480, height=320)
    )


def plot_decision_boundary(
    X_train_2d: np.ndarray,
    y_train: np.ndarray,
    X_all_2d: np.ndarray,
    y_all: np.ndarray,
    *,
    class_levels: list[str],
    x_title: str,
    y_title: str,
    target_name: str,
    fit_2d_fn: Callable[[np.ndarray, np.ndarray], Any] | None = None,
    show_points: bool = True,
    show_legend: bool = True,
    row_ids: list[int] | None = None,
    grid_res: int = 36,
    width: int = 420,
    height: int = 340,
) -> alt.LayerChart:
    """2D decision boundary region map with optional observation scatter overlay."""
    x_min, x_max = float(np.min(X_all_2d[:, 0])), float(np.max(X_all_2d[:, 0]))
    y_min, y_max = float(np.min(X_all_2d[:, 1])), float(np.max(X_all_2d[:, 1]))
    dx = max(1e-6, (x_max - x_min) * 0.05)
    dy = max(1e-6, (y_max - y_min) * 0.05)
    x_lo, x_hi = x_min - dx, x_max + dx
    y_lo, y_hi = y_min - dy, y_max + dy

    x_edges = np.linspace(x_lo, x_hi, grid_res + 1)
    y_edges = np.linspace(y_lo, y_hi, grid_res + 1)
    xs = 0.5 * (x_edges[:-1] + x_edges[1:])
    ys = 0.5 * (y_edges[:-1] + y_edges[1:])
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    # Fit 2D classifier on standardized 2D coords
    mu = np.empty(2, dtype=np.float64)
    sd = np.empty(2, dtype=np.float64)
    for j in range(2):
        mj, sj = safe_mean_and_std(X_train_2d[:, j], ddof=1)
        mu[j] = mj
        sd[j] = sj if (math.isfinite(sj) and sj > 1e-12) else 1.0
    X_tr_s = (X_train_2d - mu) / sd
    grid_s = (grid - mu) / sd

    try:
        if fit_2d_fn is not None:
            clf = fit_2d_fn(X_tr_s, y_train)
        else:
            k_nn = max(1, min(5, X_tr_s.shape[0] // 3))
            clf = KNeighborsClassifier(n_neighbors=k_nn).fit(X_tr_s, y_train)
        pred_g = np.asarray(clf.predict(grid_s), dtype=np.int64).ravel()
    except Exception:
        k_nn = max(1, min(5, X_tr_s.shape[0] // 3))
        clf = KNeighborsClassifier(n_neighbors=k_nn).fit(X_tr_s, y_train)
        pred_g = np.asarray(clf.predict(grid_s), dtype=np.int64).ravel()

    pred_mat = pred_g.reshape(grid_res, grid_res)
    # Merge contiguous same-class cells horizontally, then identical spans vertically,
    # eliminating internal tile seams and shrinking the VL6 payload cleanly.
    active_runs: dict[tuple[int, int, int], list[int]] = {}
    merged_rects: list[dict[str, Any]] = []
    for r_i in range(grid_res):
        row_runs: dict[tuple[int, int, int], list[int]] = {}
        c_start = 0
        while c_start < grid_res:
            cls_v = int(pred_mat[r_i, c_start])
            c_end = c_start + 1
            while c_end < grid_res and int(pred_mat[r_i, c_end]) == cls_v:
                c_end += 1
            key = (c_start, c_end, cls_v)
            if key in active_runs:
                span = active_runs.pop(key)
                span[1] = r_i + 1
                row_runs[key] = span
            else:
                row_runs[key] = [r_i, r_i + 1]
            c_start = c_end
        for (cs, ce, cv), (rs, re) in active_runs.items():
            merged_rects.append(
                {
                    "x1": float(x_edges[cs]),
                    "x2": float(x_edges[ce]),
                    "y1": float(y_edges[rs]),
                    "y2": float(y_edges[re]),
                    "Class": class_levels[cv] if 0 <= cv < len(class_levels) else str(cv),
                }
            )
        active_runs = row_runs
    for (cs, ce, cv), (rs, re) in active_runs.items():
        merged_rects.append(
            {
                "x1": float(x_edges[cs]),
                "x2": float(x_edges[ce]),
                "y1": float(y_edges[rs]),
                "y2": float(y_edges[re]),
                "Class": class_levels[cv] if 0 <= cv < len(class_levels) else str(cv),
            }
        )
    grid_df = pl.DataFrame(merged_rects)

    color_enc = alt.Color(
        "Class:N",
        sort=class_levels,
        scale=alt.Scale(domain=class_levels),
        legend=alt.Legend(title=target_name, symbolOpacity=1.0) if show_legend else None,
    )
    stroke_enc = alt.Stroke(
        "Class:N",
        sort=class_levels,
        scale=alt.Scale(domain=class_levels),
        legend=alt.Legend(title=target_name, symbolOpacity=1.0) if show_legend else None,
    )

    bg_layer = (
        alt.Chart(grid_df)
        .mark_rect(opacity=0.28, strokeWidth=0.5, clip=True)
        .encode(
            x=alt.X("x1:Q", title=x_title, scale=alt.Scale(domain=[x_lo, x_hi], nice=False)),
            x2=alt.X2("x2:Q"),
            y=alt.Y("y1:Q", title=y_title, scale=alt.Scale(domain=[y_lo, y_hi], nice=False)),
            y2=alt.Y2("y2:Q"),
            color=color_enc,
            stroke=stroke_enc,
        )
    )

    layers: list[alt.Chart] = [bg_layer]
    if show_points:
        pt_dict: dict[str, Any] = {
            "x": X_all_2d[:, 0].tolist(),
            "y": X_all_2d[:, 1].tolist(),
            "Class": [class_levels[int(c)] for c in y_all],
        }
        if row_ids is not None and len(row_ids) == X_all_2d.shape[0]:
            pt_dict["_row_id"] = row_ids
        pt_df = pl.DataFrame(pt_dict)
        pt_size = 44 if min(width, height) >= 280 else 32
        pts_layer = (
            alt.Chart(pt_df)
            .mark_circle(size=pt_size, opacity=0.9, stroke="white", strokeWidth=0.6, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[x_lo, x_hi], nice=False)),
                y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[y_lo, y_hi], nice=False)),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("Class:N", title=target_name),
                    alt.Tooltip("x:Q", title=x_title, format=".3f"),
                    alt.Tooltip("y:Q", title=y_title, format=".3f"),
                ],
            )
        )
        layers.append(pts_layer)

    chart = alt.layer(*layers)
    if show_legend:
        chart = chart.resolve_scale(color="shared", stroke="shared").resolve_legend(color="shared", stroke="shared")
    return chart.properties(width=width, height=height)


def plot_decision_boundary_matrix(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_all: np.ndarray,
    y_all: np.ndarray,
    *,
    feature_names: list[str],
    class_levels: list[str],
    target_name: str,
    fit_2d_fn: Callable[[np.ndarray, np.ndarray], Any] | None = None,
    show_points: bool = True,
    show_legend: bool = True,
    row_ids: list[int] | None = None,
    max_features: int = 4,
    grid_res: int = 30,
) -> alt.LayerChart | alt.VConcatChart:
    """Lower-triangular pairwise Decision Boundary Matrix for 2..4 numeric features."""
    l_use = min(int(X_all.shape[1]), len(feature_names), int(max_features))
    if l_use <= 2:
        return plot_decision_boundary(
            X_train[:, [0, 1]],
            y_train,
            X_all[:, [0, 1]],
            y_all,
            class_levels=class_levels,
            x_title=feature_names[0],
            y_title=feature_names[1],
            target_name=target_name,
            fit_2d_fn=fit_2d_fn,
            show_points=show_points,
            show_legend=show_legend,
            row_ids=row_ids,
            grid_res=36,
            width=420,
            height=340,
        )

    cell_size = max(170, min(230, 580 // (l_use - 1)))
    row_charts: list[alt.LayerChart | alt.HConcatChart] = []
    for r in range(1, l_use):
        col_charts: list[alt.LayerChart] = []
        for c in range(r):
            panel = plot_decision_boundary(
                X_train[:, [c, r]],
                y_train,
                X_all[:, [c, r]],
                y_all,
                class_levels=class_levels,
                x_title=feature_names[c],
                y_title=feature_names[r],
                target_name=target_name,
                fit_2d_fn=fit_2d_fn,
                show_points=show_points,
                show_legend=show_legend,
                row_ids=None,
                grid_res=grid_res,
                width=cell_size,
                height=cell_size,
            )
            col_charts.append(panel)
        if len(col_charts) == 1:
            row_charts.append(col_charts[0])
        else:
            row_charts.append(alt.hconcat(*col_charts, spacing=12))

    mat_chart = alt.vconcat(*row_charts, spacing=12)
    if show_legend:
        mat_chart = mat_chart.resolve_scale(color="shared", stroke="shared").resolve_legend(
            color="shared", stroke="shared"
        )
    return mat_chart


def _loess_smooth_1d(x: np.ndarray, y: np.ndarray, span: float = 0.75) -> np.ndarray | None:
    """Tricube-weighted local linear regression (LOESS) matching R `stats::loess`."""
    n = int(x.size)
    if n < 5:
        return None
    k = max(3, min(n, int(math.ceil(span * n))))
    y_hat = np.empty(n, dtype=np.float64)
    for i in range(n):
        dists = np.abs(x - x[i])
        idx = np.argpartition(dists, k - 1)[:k]
        max_d = float(np.max(dists[idx]))
        if max_d <= 1e-12:
            y_hat[i] = float(np.mean(y[idx]))
            continue
        u = np.clip(dists[idx] / max_d, 0.0, 1.0)
        w = (1.0 - u**3) ** 3
        dx = x[idx] - x[i]
        sw = float(np.sum(w))
        if sw <= 1e-12:
            y_hat[i] = float(np.mean(y[idx]))
            continue
        swx = float(np.sum(w * dx))
        swxx = float(np.sum(w * dx * dx))
        swy = float(np.sum(w * y[idx]))
        swxy = float(np.sum(w * dx * y[idx]))
        denom = sw * swxx - swx * swx
        if abs(denom) > 1e-12:
            y_hat[i] = (swxx * swy - swx * swxy) / denom
        else:
            y_hat[i] = swy / sw
    return y_hat if np.all(np.isfinite(y_hat)) else None


def plot_boosting_oob(
    trees: list[float] | np.ndarray,
    oob_improve: list[float] | np.ndarray,
    *,
    y_title: str,
    optimal_x: float | None = None,
    optimal_label: str | None = None,
    width: int = 440,
    height: int = 320,
) -> alt.LayerChart | alt.Chart:
    """Boosting Out-of-Bag improvement curve with LOESS smooth trend and y = 0 reference rule."""
    tx = np.asarray(trees, dtype=np.float64).ravel()
    ty = np.asarray(oob_improve, dtype=np.float64).ravel()
    ok = np.isfinite(tx) & np.isfinite(ty)
    tx, ty = tx[ok], ty[ok]
    series: dict[str, tuple[list[float] | np.ndarray, list[float] | np.ndarray]] = {
        "Training OOB": (tx, ty),
    }
    if tx.size >= 5:
        sm = _loess_smooth_1d(tx, ty, span=0.75)
        if sm is not None:
            series["Smoothed trend"] = (tx, sm)
    return plot_line_curve(
        series,
        x_title="Number of Trees",
        y_title=y_title,
        legend_title="Series",
        show_legend=True,
        show_points=tx.size <= 10,
        optimal_x=optimal_x,
        optimal_label=optimal_label,
        zero_rule=True,
        integer_x=True,
        width=width,
        height=height,
    )


def plot_line_curve(
    series_map: dict[str, tuple[list[float] | np.ndarray, list[float] | np.ndarray]],
    *,
    x_title: str,
    y_title: str,
    legend_title: str = "Series",
    show_legend: bool = True,
    show_points: bool = False,
    optimal_x: float | None = None,
    optimal_y: float | None = None,
    optimal_label: str | None = None,
    highlight_optimal_point: bool = False,
    zero_rule: bool = False,
    integer_x: bool = False,
    log_x: bool = False,
    width: int = 420,
    height: int = 300,
) -> alt.LayerChart | alt.Chart:
    """Versatile single- or multi-series line chart with optional optimal marker and discrete x support."""
    rows: list[dict[str, Any]] = []
    series_order = list(series_map.keys())
    all_x: list[float] = []
    all_y: list[float] = []
    for sname, (xs, ys) in series_map.items():
        for idx, (xv, yv) in enumerate(zip(xs, ys)):
            xf = float(xv)
            yf = float(yv)
            if np.isfinite(xf) and np.isfinite(yf):
                rows.append({"x": xf, "y": yf, "Series": sname, "Order": idx})
                all_x.append(xf)
                all_y.append(yf)

    if not rows:
        rows = [{"x": 0.0, "y": 0.0, "Series": series_order[0] if series_order else "Value", "Order": 0}]
        all_x = [0.0]
        all_y = [0.0]

    df = pl.DataFrame(rows)

    x_axis_kw: dict[str, Any] = {}
    if log_x:
        x_scale = alt.Scale(type="log")
    elif integer_x:
        x_lo = float(min(all_x))
        x_hi = float(max(all_x))
        i_lo = int(math.floor(x_lo))
        i_hi = int(math.ceil(x_hi))
        span_i = max(0, i_hi - i_lo)
        if span_i <= 15:
            x_axis_kw["axis"] = alt.Axis(values=list(range(i_lo, i_hi + 1)), format="d", tickMinStep=1)
            pad_x = 0.35 if span_i > 0 else 0.5
            x_scale = alt.Scale(domain=[float(i_lo) - pad_x, float(i_hi) + pad_x], zero=False, nice=False)
        else:
            x_axis_kw["axis"] = alt.Axis(tickMinStep=1)
            pad_x = max(0.35, 0.02 * float(span_i))
            x_scale = alt.Scale(domain=[x_lo - pad_x, x_hi + pad_x], zero=False, nice=False)
    else:
        x_scale = alt.Scale(zero=False)

    y_lo_v = float(min(all_y))
    y_hi_v = float(max(all_y))
    if zero_rule:
        y_lo_v = min(y_lo_v, 0.0)
        y_hi_v = max(y_hi_v, 0.0)
    if y_hi_v - y_lo_v < 1e-9:
        # Avoid degenerate single-tick y-axis when all values are identical (e.g. flat accuracy = 1.0)
        if 0.0 <= y_lo_v <= 1.0:
            dom_lo = max(0.0, round(y_lo_v - 0.4, 2)) if y_lo_v >= 0.6 else max(0.0, y_lo_v - 0.2)
            dom_hi = min(1.05, y_hi_v + 0.05) if y_hi_v >= 0.95 else min(1.0, y_hi_v + 0.2)
            y_scale = alt.Scale(domain=[dom_lo, dom_hi], zero=False, nice=False)
        else:
            pad_y = max(0.5, 0.1 * abs(y_lo_v))
            y_scale = alt.Scale(domain=[y_lo_v - pad_y, y_hi_v + pad_y], zero=False)
    else:
        y_scale = alt.Scale(zero=False)

    multi = len(series_order) > 1
    x_enc = alt.X("x:Q", title=x_title, scale=x_scale, **x_axis_kw)
    y_enc = alt.Y("y:Q", title=y_title, scale=y_scale)

    enc: dict[str, Any] = {
        "x": x_enc,
        "y": y_enc,
        "order": alt.Order("Order:Q"),
        "tooltip": [
            alt.Tooltip("Series:N", title=legend_title),
            alt.Tooltip("x:Q", title=x_title, format=".4g"),
            alt.Tooltip("y:Q", title=y_title, format=".4g"),
        ],
    }
    if multi:
        enc["color"] = alt.Color(
            "Series:N",
            sort=series_order,
            legend=alt.Legend(title=legend_title) if show_legend else None,
        )

    layers: list[alt.Chart] = []

    if zero_rule:
        z_rule = (
            alt.Chart(pl.DataFrame({"y0": [0.0]}))
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.65, clip=True)
            .encode(y=alt.Y("y0:Q", title=y_title, scale=y_scale))
        )
        layers.append(z_rule)

    line_chart = alt.Chart(df).mark_line(strokeWidth=2.0, point=show_points, clip=True).encode(**enc)
    layers.append(line_chart)

    if optimal_x is not None and np.isfinite(optimal_x):
        opt_lbl = optimal_label or f"Optimal = {optimal_x:.4g}"
        if highlight_optimal_point and optimal_y is not None and np.isfinite(optimal_y):
            opt_df = pl.DataFrame({"opt_x": [float(optimal_x)], "opt_y": [float(optimal_y)], "label": [opt_lbl]})
            opt_pt = (
                alt.Chart(opt_df)
                .mark_point(filled=True, size=105, opacity=1.0, stroke="#FFFFFF", strokeWidth=1.5, clip=True)
                .encode(
                    x=alt.X("opt_x:Q", title=x_title, scale=x_scale, **x_axis_kw),
                    y=alt.Y("opt_y:Q", title=y_title, scale=y_scale),
                    fill=alt.Fill(
                        "label:N",
                        scale=alt.Scale(domain=[opt_lbl], range=["#DC2626"]),
                        legend=alt.Legend(
                            title="Selected",
                            symbolOpacity=1.0,
                            symbolStrokeColor="#FFFFFF",
                            symbolStrokeWidth=1.5,
                        )
                        if show_legend
                        else None,
                    ),
                    tooltip=[
                        alt.Tooltip("label:N", title="Selected"),
                        alt.Tooltip("opt_x:Q", title=x_title, format=".4g"),
                        alt.Tooltip("opt_y:Q", title=y_title, format=".4g"),
                    ],
                )
            )
            layers.append(opt_pt)
        else:
            rule_df = pl.DataFrame({"opt_x": [float(optimal_x)], "label": [opt_lbl]})
            rule = (
                alt.Chart(rule_df)
                .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
                .encode(
                    x=alt.X("opt_x:Q", title=x_title, scale=x_scale, **x_axis_kw),
                    tooltip=[alt.Tooltip("label:N", title="Selected")],
                )
            )
            layers.append(rule)

    if len(layers) == 1:
        return line_chart.properties(width=width, height=height)
    out = alt.layer(*layers)
    if multi:
        out = out.resolve_scale(color="shared").resolve_legend(color="shared")
    return out.properties(width=width, height=height)


def plot_bar_importance(
    labels: list[str],
    values: list[float] | np.ndarray,
    *,
    x_title: str,
    y_title: str | None = None,
    width: int = 420,
) -> alt.Chart:
    """Horizontal sorted bar chart for feature importance / relative influence / node purity."""
    pairs = [(str(l), float(v)) for l, v in zip(labels, values) if np.isfinite(float(v))]
    pairs.sort(key=lambda t: -t[1])
    if not pairs:
        pairs = [("None", 0.0)]
    order = [p[0] for p in pairs]
    df = pl.DataFrame({"Feature": order, "Value": [p[1] for p in pairs]})
    height = max(160, min(520, 26 * len(pairs) + 60))
    tt_y_title = y_title if y_title is not None else "Feature"
    return (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            x=alt.X(
                "Value:Q",
                title=x_title,
                scale=alt.Scale(nice=6),
                axis=alt.Axis(tickCount=6),
            ),
            y=alt.Y("Feature:N", sort=order, title=y_title),
            tooltip=[
                alt.Tooltip("Feature:N", title=tt_y_title),
                alt.Tooltip("Value:Q", title=x_title, format=".4f"),
            ],
        )
        .properties(width=width, height=height)
    )


def plot_decision_tree(
    tree_estimator: Any,
    feature_names: list[str],
    *,
    class_levels: list[str] | None = None,
    max_display_depth: int = 5,
) -> alt.LayerChart:
    """Clean boxed node-link Vega-Lite v6 visualization of an sklearn DecisionTree with clipped edges."""
    tree = tree_estimator.tree_
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    leaf_counter = [0]

    def _layout(node_id: int, depth: int) -> float:
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        is_leaf = left == right or depth >= max_display_depth
        if is_leaf:
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
        else:
            x_l = _layout(left, depth + 1)
            x_r = _layout(right, depth + 1)
            x = 0.5 * (x_l + x_r)
            edges.append({"px": x, "pd": float(depth), "cx": x_l, "cd": float(depth + 1), "branch": "Yes"})
            edges.append({"px": x, "pd": float(depth), "cx": x_r, "cd": float(depth + 1), "branch": "No"})

        n_samples = int(tree.n_node_samples[node_id])
        if is_leaf:
            vals = tree.value[node_id].ravel()
            if class_levels:
                pred_c = (
                    class_levels[int(np.argmax(vals))]
                    if int(np.argmax(vals)) < len(class_levels)
                    else str(int(np.argmax(vals)))
                )
                top_line = pred_c if len(pred_c) <= 18 else (pred_c[:15] + "...")
                lbl = f"{top_line}\nn = {n_samples}"
                tt_lbl = f"{pred_c} (n={n_samples})"
            else:
                lbl = f"{float(vals[0]):.2f}\nn = {n_samples}"
                tt_lbl = f"{float(vals[0]):.2f} (n={n_samples})"
            kind = "Leaf"
        else:
            f_idx = int(tree.feature[node_id])
            fname = feature_names[f_idx] if 0 <= f_idx < len(feature_names) else f"X{f_idx}"
            thr = float(tree.threshold[node_id])
            f_short = fname if len(fname) <= 14 else (fname[:11] + "...")
            lbl = f"{f_short} \u2264 {thr:.2f}\nn = {n_samples}"
            tt_lbl = f"{fname} \u2264 {thr:.2f} (n={n_samples})"
            kind = "Split"

        nodes.append({"x": x, "depth": float(depth), "label": lbl, "tt_label": tt_lbl, "kind": kind, "n": n_samples})
        return x

    _layout(0, 0)
    max_depth = max((n["depth"] for n in nodes), default=1.0)
    max_x = max((n["x"] for n in nodes), default=1.0)
    n_leaves = max(1, leaf_counter[0])

    # Flip y so root is at top (y = max_depth) and deepest leaves are at bottom (y = 0)
    box_hy = 0.24
    # Horizontal half-width in data coordinates, guaranteed < 0.44 so adjacent leaves never touch
    max_line_chars = max(
        (max(len(part) for part in str(nd["label"]).split("\n")) for nd in nodes),
        default=10,
    )
    width = max(500, min(860, int(max(125, max_line_chars * 8.5) * max(2, n_leaves))))
    height = max(300, min(620, int(105 * (max_depth + 1))))

    x_dom = [-0.6, max(1.0, max_x) + 0.6]
    y_dom = [-0.45, max(1.0, max_depth) + 0.45]
    x_span = x_dom[1] - x_dom[0]
    px_per_x = float(width) / max(1e-6, x_span)

    node_rows: list[dict[str, Any]] = []
    for nd in nodes:
        y_val = max_depth - nd["depth"]
        longest = max(len(part) for part in str(nd["label"]).split("\n"))
        desired_px = max(68.0, longest * 6.8 + 18.0)
        box_hx = min(0.43, 0.5 * desired_px / max(1.0, px_per_x))
        node_rows.append(
            {
                "x": nd["x"],
                "y": y_val,
                "x1": nd["x"] - box_hx,
                "x2": nd["x"] + box_hx,
                "y1": y_val - box_hy,
                "y2": y_val + box_hy,
                "label": nd["label"],
                "tt_label": nd["tt_label"],
                "kind": nd["kind"],
                "n": nd["n"],
            }
        )

    node_df = pl.DataFrame(node_rows)
    kind_order = ["Split", "Leaf"]
    fill_scale = alt.Scale(domain=kind_order, range=["#DBEAFE", "#FEF3C7"])
    stroke_scale = alt.Scale(domain=kind_order, range=["#1D4ED8", "#D97706"])

    x_enc_none = alt.X("x:Q", axis=None, scale=alt.Scale(domain=x_dom, nice=False))
    y_enc_none = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=y_dom, nice=False))

    layers: list[alt.Chart] = []
    edge_label_layers: list[alt.Chart] = []

    if edges:
        # Clip edges to terminate cleanly at parent bottom border and child top border
        clipped_edges = [
            {
                "x": e["px"],
                "y": (max_depth - e["pd"]) - box_hy,
                "x2": e["cx"],
                "y2": (max_depth - e["cd"]) + box_hy,
                "mx": 0.5 * (e["px"] + e["cx"]),
                "my": 0.5 * (((max_depth - e["pd"]) - box_hy) + ((max_depth - e["cd"]) + box_hy)),
                "branch": e["branch"],
            }
            for e in edges
        ]
        edge_df = pl.DataFrame(clipped_edges)
        edge_layer = (
            alt.Chart(edge_df)
            .mark_rule(strokeWidth=1.5, opacity=0.75, clip=True)
            .encode(
                x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=x_dom, nice=False)),
                y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=y_dom, nice=False)),
                x2=alt.X2("x2:Q"),
                y2=alt.Y2("y2:Q"),
            )
        )
        layers.append(edge_layer)

        yes_edges = [e for e in clipped_edges if e["branch"] == "Yes"]
        no_edges = [e for e in clipped_edges if e["branch"] == "No"]
        if yes_edges:
            edge_label_layers.append(
                alt.Chart(pl.DataFrame(yes_edges))
                .mark_text(fontSize=9.5, fontWeight="bold", align="right", baseline="bottom", dx=-7, dy=-3, clip=True)
                .encode(
                    x=alt.X("mx:Q", axis=None, scale=alt.Scale(domain=x_dom, nice=False)),
                    y=alt.Y("my:Q", axis=None, scale=alt.Scale(domain=y_dom, nice=False)),
                    text=alt.Text("branch:N"),
                )
            )
        if no_edges:
            edge_label_layers.append(
                alt.Chart(pl.DataFrame(no_edges))
                .mark_text(fontSize=9.5, fontWeight="bold", align="left", baseline="bottom", dx=7, dy=-3, clip=True)
                .encode(
                    x=alt.X("mx:Q", axis=None, scale=alt.Scale(domain=x_dom, nice=False)),
                    y=alt.Y("my:Q", axis=None, scale=alt.Scale(domain=y_dom, nice=False)),
                    text=alt.Text("branch:N"),
                )
            )

    box_layer = (
        alt.Chart(node_df)
        .mark_rect(cornerRadius=6, strokeWidth=1.4, clip=True)
        .encode(
            x=alt.X("x1:Q", axis=None, scale=alt.Scale(domain=x_dom, nice=False)),
            x2=alt.X2("x2:Q"),
            y=alt.Y("y1:Q", axis=None, scale=alt.Scale(domain=y_dom, nice=False)),
            y2=alt.Y2("y2:Q"),
            fill=alt.Fill("kind:N", sort=kind_order, scale=fill_scale, legend=alt.Legend(title="Node")),
            stroke=alt.Stroke("kind:N", sort=kind_order, scale=stroke_scale, legend=alt.Legend(title="Node")),
            tooltip=[
                alt.Tooltip("tt_label:N", title="Rule / Prediction"),
                alt.Tooltip("kind:N", title="Node"),
                alt.Tooltip("n:Q", title="Samples", format="d"),
            ],
        )
    )
    text_layer = (
        alt.Chart(node_df)
        .mark_text(
            fontSize=10,
            fontWeight="bold",
            align="center",
            baseline="middle",
            lineBreak="\n",
            color="#0F172A",
            clip=True,
        )
        .encode(
            x=x_enc_none,
            y=y_enc_none,
            text=alt.Text("label:N"),
        )
    )
    layers.extend([box_layer, text_layer, *edge_label_layers])
    return (
        alt.layer(*layers)
        .resolve_scale(fill="shared", stroke="shared")
        .resolve_legend(fill="shared", stroke="shared")
        .properties(width=width, height=height)
    )


def plot_neural_network(
    coefs: list[np.ndarray],
    input_names: list[str],
    output_names: list[str],
    *,
    intercepts: list[np.ndarray] | None = None,
    max_nodes_per_layer: int = 12,
) -> alt.LayerChart:
    """Clean layered node-link diagram of MLP weights and biases with clipped edges and collision-free labels."""
    layer_sizes = [coefs[0].shape[0]] + [w.shape[1] for w in coefs]
    n_layers = len(layer_sizes)
    has_bias = intercepts is not None and len(intercepts) == len(coefs)

    node_rows: list[dict[str, Any]] = []
    pos_map: dict[tuple[int, int], tuple[float, float]] = {}
    lbl_map: dict[tuple[int, int], str] = {}

    for l_idx, sz in enumerate(layer_sizes):
        shown = min(sz, max_nodes_per_layer)
        ys = np.linspace(1.0, -1.0, shown) if shown > 1 else np.array([0.0])
        if l_idx == 0:
            l_kind = "Input"
        elif l_idx == n_layers - 1:
            l_kind = "Output"
        else:
            l_kind = "Hidden"
        for n_i in range(shown):
            x_v = float(l_idx)
            y_v = float(ys[n_i])
            pos_map[(l_idx, n_i)] = (x_v, y_v)
            if l_idx == 0 and n_i < len(input_names):
                lbl = input_names[n_i]
            elif l_idx == n_layers - 1 and n_i < len(output_names):
                lbl = output_names[n_i]
            else:
                lbl = f"H{l_idx}.{n_i + 1}"
            lbl_map[(l_idx, n_i)] = lbl
            node_rows.append({"x": x_v, "y": y_v, "label": lbl, "Layer": l_kind})

    bias_y = 1.24
    if has_bias:
        for l_idx in range(n_layers - 1):
            bx = float(l_idx) + 0.5
            node_rows.append({"x": bx, "y": bias_y, "label": "Bias", "Layer": "Bias"})

    width = max(520, 175 * max(2, n_layers - 1))
    height = max(360 if has_bias else 340, min(580, 48 * max(layer_sizes) + (40 if has_bias else 0)))
    x_dom = [-0.65, float(n_layers - 1) + 0.65]
    y_dom = [-1.25, 1.50] if has_bias else [-1.25, 1.25]
    x_span = x_dom[1] - x_dom[0]
    y_span = y_dom[1] - y_dom[0]

    def _clip_edge(
        x1: float, y1: float, x2: float, y2: float, r_start_px: float, r_end_px: float
    ) -> tuple[float, float, float, float]:
        dx_px = (x2 - x1) / x_span * float(width)
        dy_px = (y2 - y1) / y_span * float(height)
        len_px = math.hypot(dx_px, dy_px)
        if len_px > (r_start_px + r_end_px + 2.0):
            f0 = r_start_px / len_px
            f1 = 1.0 - (r_end_px / len_px)
            return (
                x1 + f0 * (x2 - x1),
                y1 + f0 * (y2 - y1),
                x1 + f1 * (x2 - x1),
                y1 + f1 * (y2 - y1),
            )
        return x1, y1, x2, y2

    edge_rows: list[dict[str, Any]] = []
    for l_idx, W in enumerate(coefs):
        s_in = min(W.shape[0], max_nodes_per_layer)
        s_out = min(W.shape[1], max_nodes_per_layer)
        b_vec = (
            np.asarray(intercepts[l_idx], dtype=np.float64).ravel()
            if has_bias and intercepts is not None
            else None
        )
        max_abs = float(np.max(np.abs(W[:s_in, :s_out]))) if W.size else 1.0
        if b_vec is not None and b_vec.size >= s_out and s_out > 0:
            max_abs = max(max_abs, float(np.max(np.abs(b_vec[:s_out]))))
        max_abs = max(max_abs, 1e-6)
        r_start_px = 10.5 if l_idx == 0 else 15.0
        r_end_px = 10.5 if (l_idx + 1) == (n_layers - 1) else 15.0
        for i in range(s_in):
            x1, y1 = pos_map[(l_idx, i)]
            from_lbl = lbl_map[(l_idx, i)]
            for j in range(s_out):
                x2, y2 = pos_map[(l_idx + 1, j)]
                ex1, ey1, ex2, ey2 = _clip_edge(x1, y1, x2, y2, r_start_px, r_end_px)
                w = float(W[i, j])
                edge_rows.append(
                    {
                        "From": from_lbl,
                        "To": lbl_map[(l_idx + 1, j)],
                        "x": ex1,
                        "y": ey1,
                        "x2": ex2,
                        "y2": ey2,
                        "Weight": w,
                        "AbsWeight": abs(w) / max_abs,
                        "Sign": "Positive" if w >= 0 else "Negative",
                    }
                )
        if b_vec is not None:
            bx = float(l_idx) + 0.5
            for j in range(min(s_out, b_vec.size)):
                w = float(b_vec[j])
                if not math.isfinite(w):
                    continue
                x2, y2 = pos_map[(l_idx + 1, j)]
                ex1, ey1, ex2, ey2 = _clip_edge(bx, bias_y, x2, y2, 10.5, r_end_px)
                edge_rows.append(
                    {
                        "From": "Bias",
                        "To": lbl_map[(l_idx + 1, j)],
                        "x": ex1,
                        "y": ey1,
                        "x2": ex2,
                        "y2": ey2,
                        "Weight": w,
                        "AbsWeight": abs(w) / max_abs,
                        "Sign": "Positive" if w >= 0 else "Negative",
                    }
                )

    node_df = pl.DataFrame(node_rows)
    edge_df = (
        pl.DataFrame(edge_rows)
        if edge_rows
        else pl.DataFrame(
            {
                "From": ["Input"],
                "To": ["Output"],
                "x": [0.0],
                "y": [0.0],
                "x2": [1.0],
                "y2": [0.0],
                "Weight": [0.0],
                "AbsWeight": [0.1],
                "Sign": ["Positive"],
            }
        )
    )

    x_sc = alt.Scale(domain=x_dom, nice=False)
    y_sc = alt.Scale(domain=y_dom, nice=False)

    layer_domain = ["Input", "Hidden", "Output", "Bias"] if has_bias else ["Input", "Hidden", "Output"]
    layer_range = ["#E69F00", "#0284C7", "#009E73", "#D97706"] if has_bias else ["#E69F00", "#0284C7", "#009E73"]
    fill_enc = alt.Fill(
        "Layer:N",
        sort=layer_domain,
        scale=alt.Scale(domain=layer_domain, range=layer_range),
        legend=alt.Legend(title="Layer"),
    )

    edge_layer = (
        alt.Chart(edge_df)
        .mark_rule(opacity=0.68, clip=True)
        .encode(
            x=alt.X("x:Q", axis=None, scale=x_sc),
            y=alt.Y("y:Q", axis=None, scale=y_sc),
            x2=alt.X2("x2:Q"),
            y2=alt.Y2("y2:Q"),
            strokeWidth=alt.StrokeWidth("AbsWeight:Q", scale=alt.Scale(range=[0.6, 3.2]), legend=None),
            color=alt.Color(
                "Sign:N",
                sort=["Positive", "Negative"],
                scale=alt.Scale(domain=["Positive", "Negative"], range=["#0072B2", "#D55E00"]),
                legend=alt.Legend(title="Weight Sign"),
            ),
            tooltip=[
                alt.Tooltip("From:N", title="From"),
                alt.Tooltip("To:N", title="To"),
                alt.Tooltip("Weight:Q", format=".4f"),
                alt.Tooltip("Sign:N", title="Sign"),
            ],
        )
    )

    io_df = node_df.filter(pl.col("Layer") != "Hidden")
    hid_df = node_df.filter(pl.col("Layer") == "Hidden")
    in_df = node_df.filter(pl.col("Layer") == "Input")
    out_df = node_df.filter(pl.col("Layer") == "Output")
    bias_df = node_df.filter(pl.col("Layer") == "Bias")

    layers: list[alt.Chart] = [edge_layer]

    if io_df.height > 0:
        layers.append(
            alt.Chart(io_df)
            .mark_circle(size=240, stroke="#FFFFFF", strokeWidth=1.2, clip=True)
            .encode(
                x=alt.X("x:Q", axis=None, scale=x_sc),
                y=alt.Y("y:Q", axis=None, scale=y_sc),
                fill=fill_enc,
                tooltip=[alt.Tooltip("label:N", title="Node"), alt.Tooltip("Layer:N")],
            )
        )
    if hid_df.height > 0:
        layers.append(
            alt.Chart(hid_df)
            .mark_circle(size=660, stroke="#FFFFFF", strokeWidth=1.3, clip=True)
            .encode(
                x=alt.X("x:Q", axis=None, scale=x_sc),
                y=alt.Y("y:Q", axis=None, scale=y_sc),
                fill=fill_enc,
                tooltip=[alt.Tooltip("label:N", title="Node"), alt.Tooltip("Layer:N")],
            )
        )
        layers.append(
            alt.Chart(hid_df)
            .mark_text(fontSize=9.5, fontWeight="bold", align="center", baseline="middle", color="#FFFFFF", clip=True)
            .encode(
                x=alt.X("x:Q", axis=None, scale=x_sc),
                y=alt.Y("y:Q", axis=None, scale=y_sc),
                text=alt.Text("label:N"),
            )
        )
    if in_df.height > 0:
        layers.append(
            alt.Chart(in_df)
            .mark_text(align="right", dx=-14, baseline="middle", fontSize=10.5, fontWeight="bold", clip=True)
            .encode(
                x=alt.X("x:Q", axis=None, scale=x_sc),
                y=alt.Y("y:Q", axis=None, scale=y_sc),
                text=alt.Text("label:N"),
            )
        )
    if out_df.height > 0:
        layers.append(
            alt.Chart(out_df)
            .mark_text(align="left", dx=14, baseline="middle", fontSize=10.5, fontWeight="bold", clip=True)
            .encode(
                x=alt.X("x:Q", axis=None, scale=x_sc),
                y=alt.Y("y:Q", axis=None, scale=y_sc),
                text=alt.Text("label:N"),
            )
        )
    if bias_df.height > 0:
        layers.append(
            alt.Chart(bias_df)
            .mark_text(align="center", dy=-14, fontSize=10, fontWeight="bold", clip=True)
            .encode(
                x=alt.X("x:Q", axis=None, scale=x_sc),
                y=alt.Y("y:Q", axis=None, scale=y_sc),
                text=alt.Text("label:N"),
            )
        )

    return (
        alt.layer(*layers)
        .resolve_scale(color="independent", fill="shared")
        .resolve_legend(color="independent", fill="shared")
        .properties(width=width, height=height)
    )


# ---------------------------------------------------------------------------
# Clustering Plots
# ---------------------------------------------------------------------------


def plot_cluster_tsne(
    coords: np.ndarray,
    cluster_labels: list[str],
    *,
    cluster_order: list[str],
    row_ids: list[int] | None = None,
    show_labels: bool = False,
    show_legend: bool = True,
) -> alt.LayerChart | alt.Chart:
    """2D t-SNE scatter plot colored by cluster assignment."""
    d: dict[str, Any] = {
        "Dim1": coords[:, 0].tolist(),
        "Dim2": coords[:, 1].tolist(),
        "Cluster": cluster_labels,
        "Case": [str(i + 1) for i in range(coords.shape[0])],
    }
    if row_ids is not None and len(row_ids) == coords.shape[0]:
        d["_row_id"] = row_ids
    df = pl.DataFrame(d)

    color_enc = alt.Color(
        "Cluster:N",
        sort=cluster_order,
        legend=alt.Legend(title="Cluster") if show_legend else None,
    )
    pts = (
        alt.Chart(df)
        .mark_circle(size=55, opacity=0.8, clip=True)
        .encode(
            x=alt.X("Dim1:Q", title="t-SNE Dimension 1", scale=alt.Scale(zero=False)),
            y=alt.Y("Dim2:Q", title="t-SNE Dimension 2", scale=alt.Scale(zero=False)),
            color=color_enc,
            tooltip=[
                alt.Tooltip("Case:N"),
                alt.Tooltip("Cluster:N"),
                alt.Tooltip("Dim1:Q", format=".3f"),
                alt.Tooltip("Dim2:Q", format=".3f"),
            ],
        )
    )
    if not show_labels:
        return pts.properties(width=420, height=340)

    txt = (
        alt.Chart(df)
        .mark_text(dy=-8, fontSize=9, clip=True)
        .encode(
            x=alt.X("Dim1:Q", title="t-SNE Dimension 1"),
            y=alt.Y("Dim2:Q", title="t-SNE Dimension 2"),
            text=alt.Text("Case:N"),
        )
    )
    return (
        alt.layer(pts, txt)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=420, height=340)
    )


def plot_cluster_means(
    X: np.ndarray,
    cluster_labels: list[str],
    feature_names: list[str],
    *,
    cluster_order: list[str],
    bar_plot: bool = False,
    single_figure: bool = False,
) -> list[tuple[str, str, alt.Chart | alt.LayerChart | alt.FacetChart]]:
    """Cluster means (± 1 SE) plot — either one combined figure or one plot per feature."""
    rows: list[dict[str, Any]] = []
    cl_arr = np.array(cluster_labels, dtype=object)
    for f_i, fname in enumerate(feature_names):
        col = X[:, f_i]
        for cname in cluster_order:
            vals = col[cl_arr == cname]
            if vals.size == 0:
                continue
            m, sd_v = safe_mean_and_std(vals, ddof=1)
            se = float(sd_v / math.sqrt(vals.size)) if (vals.size > 1 and math.isfinite(sd_v)) else 0.0
            rows.append(
                {
                    "Feature": fname,
                    "Cluster": cname,
                    "Mean": m,
                    "Lo": m - se,
                    "Hi": m + se,
                }
            )
    df = pl.DataFrame(rows)

    if single_figure:
        if bar_plot:
            chart = (
                alt.Chart(df)
                .mark_bar(clip=True)
                .encode(
                    x=alt.X("Feature:N", sort=feature_names, title="Feature"),
                    xOffset=alt.XOffset("Cluster:N", sort=cluster_order),
                    y=alt.Y("Mean:Q", title="Mean"),
                    color=alt.Color("Cluster:N", sort=cluster_order, legend=alt.Legend(title="Cluster")),
                    tooltip=[
                        alt.Tooltip("Feature:N"),
                        alt.Tooltip("Cluster:N"),
                        alt.Tooltip("Mean:Q", format=".3f"),
                    ],
                )
                .properties(width=max(380, 75 * len(feature_names)), height=300)
            )
        else:
            line = (
                alt.Chart(df)
                .mark_line(point=True, strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("Feature:N", sort=feature_names, title="Feature"),
                    y=alt.Y("Mean:Q", title="Mean"),
                    color=alt.Color("Cluster:N", sort=cluster_order, legend=alt.Legend(title="Cluster")),
                    tooltip=[
                        alt.Tooltip("Feature:N"),
                        alt.Tooltip("Cluster:N"),
                        alt.Tooltip("Mean:Q", format=".3f"),
                    ],
                )
            )
            err = (
                alt.Chart(df)
                .mark_rule(strokeWidth=1.2, clip=True)
                .encode(
                    x=alt.X("Feature:N", sort=feature_names, title="Feature"),
                    y=alt.Y("Lo:Q", title="Mean"),
                    y2=alt.Y2("Hi:Q"),
                    color=alt.Color("Cluster:N", sort=cluster_order, legend=alt.Legend(title="Cluster")),
                )
            )
            chart = (
                alt.layer(err, line)
                .resolve_scale(color="shared")
                .resolve_legend(color="shared")
                .properties(width=max(380, 75 * len(feature_names)), height=300)
            )
        return [("cluster_means", "Cluster Mean Plot", chart)]

    # Separate plot per feature
    out: list[tuple[str, str, alt.Chart | alt.LayerChart | alt.FacetChart]] = []
    for f_i, fname in enumerate(feature_names):
        sub_df = df.filter(pl.col("Feature") == fname)
        if bar_plot:
            bar = (
                alt.Chart(sub_df)
                .mark_bar(clip=True)
                .encode(
                    x=alt.X("Cluster:N", sort=cluster_order, title="Cluster"),
                    y=alt.Y("Mean:Q", title=fname),
                    color=alt.Color("Cluster:N", sort=cluster_order, legend=None),
                    tooltip=[alt.Tooltip("Cluster:N"), alt.Tooltip("Mean:Q", format=".3f")],
                )
            )
            err = (
                alt.Chart(sub_df)
                .mark_rule(strokeWidth=1.5, clip=True)
                .encode(
                    x=alt.X("Cluster:N", sort=cluster_order, title="Cluster"),
                    y=alt.Y("Lo:Q", title=fname),
                    y2=alt.Y2("Hi:Q"),
                )
            )
            ch: alt.Chart | alt.LayerChart = alt.layer(bar, err).properties(width=340, height=240)
        else:
            pt = (
                alt.Chart(sub_df)
                .mark_point(filled=True, size=70, clip=True)
                .encode(
                    x=alt.X("Cluster:N", sort=cluster_order, title="Cluster"),
                    y=alt.Y("Mean:Q", title=fname, scale=alt.Scale(zero=False)),
                    color=alt.Color("Cluster:N", sort=cluster_order, legend=None),
                    tooltip=[alt.Tooltip("Cluster:N"), alt.Tooltip("Mean:Q", format=".3f")],
                )
            )
            err = (
                alt.Chart(sub_df)
                .mark_rule(strokeWidth=1.5, clip=True)
                .encode(
                    x=alt.X("Cluster:N", sort=cluster_order, title="Cluster"),
                    y=alt.Y("Lo:Q", title=fname),
                    y2=alt.Y2("Hi:Q"),
                    color=alt.Color("Cluster:N", sort=cluster_order, legend=None),
                )
            )
            ch = (
                alt.layer(err, pt)
                .resolve_scale(color="shared")
                .resolve_legend(color="shared")
                .properties(width=340, height=240)
            )
        out.append((f"cluster_means_{f_i}", f"Cluster Mean Plot — {fname}", ch))
    return out


def plot_cluster_densities(
    X: np.ndarray,
    cluster_labels: list[str],
    feature_names: list[str],
    *,
    cluster_order: list[str],
    single_figure: bool = False,
) -> list[tuple[str, str, alt.Chart | alt.LayerChart | alt.FacetChart]]:
    """Cluster KDE density plots per feature (either faceted single figure or per-feature)."""
    cl_arr = np.array(cluster_labels, dtype=object)
    all_rows: list[dict[str, Any]] = []

    for f_i, fname in enumerate(feature_names):
        col = X[:, f_i]
        lo, hi = float(np.min(col)), float(np.max(col))
        span = max(1e-6, hi - lo)
        grid = np.linspace(lo - 0.15 * span, hi + 0.15 * span, 80)
        for cname in cluster_order:
            vals = col[cl_arr == cname]
            sd_v = safe_std(vals, ddof=1) if vals.size >= 2 else 0.0
            if vals.size < 2 or not math.isfinite(sd_v) or sd_v <= 0.0:
                continue
            try:
                xk, yk, _ = fft_gaussian_kde(vals, n_grid=128)
                dens = np.interp(grid, xk, yk, left=0.0, right=0.0)
            except Exception:
                continue
            for idx, (xv, dv) in enumerate(zip(grid, dens)):
                all_rows.append(
                    {
                        "Feature": fname,
                        "Cluster": cname,
                        "x": float(xv),
                        "Density": float(dv),
                        "Order": idx,
                    }
                )

    if not all_rows:
        return []
    df = pl.DataFrame(all_rows)

    if single_figure:
        chart = (
            alt.Chart(df)
            .mark_area(opacity=0.30, line=True, clip=True)
            .encode(
                x=alt.X("x:Q", title="Value"),
                y=alt.Y("Density:Q", title="Density", stack=None),
                color=alt.Color("Cluster:N", sort=cluster_order, legend=alt.Legend(title="Cluster")),
            )
            .properties(width=220, height=160)
            .facet(facet=alt.Facet("Feature:N", sort=feature_names, title=None), columns=2)
            .resolve_scale(x="independent", y="independent")
        )
        return [("cluster_densities", "Cluster Density Plot", chart)]

    out: list[tuple[str, str, alt.Chart | alt.LayerChart | alt.FacetChart]] = []
    for f_i, fname in enumerate(feature_names):
        sub = df.filter(pl.col("Feature") == fname)
        if sub.height == 0:
            continue
        ch = (
            alt.Chart(sub)
            .mark_area(opacity=0.32, line=True, clip=True)
            .encode(
                x=alt.X("x:Q", title=fname),
                y=alt.Y("Density:Q", title="Density", stack=None),
                color=alt.Color("Cluster:N", sort=cluster_order, legend=alt.Legend(title="Cluster")),
            )
            .properties(width=380, height=240)
        )
        out.append((f"cluster_density_{f_i}", f"Cluster Density — {fname}", ch))
    return out


def plot_cluster_matrix(
    X: np.ndarray,
    cluster_labels: list[str],
    feature_names: list[str],
    *,
    cluster_order: list[str],
    add_ellipse: bool = False,
    row_ids: list[int] | None = None,
    max_features: int = 5,
) -> alt.Chart | alt.VConcatChart:
    """Pairwise cluster scatter matrix (with optional 95% confidence ellipses)."""
    p = min(X.shape[1], max_features)
    cl_arr = np.array(cluster_labels, dtype=object)

    if p == 2:
        return _pairwise_cluster_panel(
            X[:, 0],
            X[:, 1],
            cluster_labels,
            cluster_order=cluster_order,
            x_title=feature_names[0],
            y_title=feature_names[1],
            add_ellipse=add_ellipse,
            row_ids=row_ids,
            show_legend=True,
            size=340,
        )

    rows_charts: list[alt.HConcatChart] = []
    for i in range(p):
        row_panels: list[alt.Chart | alt.LayerChart] = []
        for j in range(p):
            if i == j:
                # Diagonal density panel
                col = X[:, i]
                lo, hi = float(np.min(col)), float(np.max(col))
                span = max(1e-6, hi - lo)
                grid = np.linspace(lo - 0.1 * span, hi + 0.1 * span, 50)
                d_rows: list[dict[str, Any]] = []
                for cname in cluster_order:
                    vals = col[cl_arr == cname]
                    sd_v = safe_std(vals, ddof=1) if vals.size >= 2 else 0.0
                    if vals.size >= 2 and math.isfinite(sd_v) and sd_v > 0.0:
                        try:
                            xk, yk, _ = fft_gaussian_kde(vals, n_grid=128)
                            dens = np.interp(grid, xk, yk, left=0.0, right=0.0)
                            for k_idx, (xv, dv) in enumerate(zip(grid, dens)):
                                d_rows.append({"x": float(xv), "d": float(dv), "Cluster": cname, "o": k_idx})
                        except Exception:
                            pass
                if d_rows:
                    diag_ch = (
                        alt.Chart(pl.DataFrame(d_rows))
                        .mark_line(strokeWidth=1.5, clip=True)
                        .encode(
                            x=alt.X("x:Q", title=feature_names[i] if i == p - 1 else None),
                            y=alt.Y("d:Q", title=feature_names[i] if j == 0 else None, axis=alt.Axis(labels=False, ticks=False)),
                            color=alt.Color("Cluster:N", sort=cluster_order, legend=alt.Legend(title="Cluster")),
                            order=alt.Order("o:Q"),
                        )
                        .properties(width=140, height=140)
                    )
                else:
                    diag_ch = (
                        alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0], "lbl": [feature_names[i]]}))
                        .mark_text(fontSize=11)
                        .encode(x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), text=alt.Text("lbl:N"))
                        .properties(width=140, height=140)
                    )
                row_panels.append(diag_ch)
            else:
                panel = _pairwise_cluster_panel(
                    X[:, j],
                    X[:, i],
                    cluster_labels,
                    cluster_order=cluster_order,
                    x_title=feature_names[j] if i == p - 1 else None,
                    y_title=feature_names[i] if j == 0 else None,
                    add_ellipse=add_ellipse,
                    row_ids=row_ids,
                    show_legend=True,
                    size=140,
                )
                row_panels.append(panel)
        rows_charts.append(alt.hconcat(*row_panels))

    return (
        alt.vconcat(*rows_charts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
    )


def _pairwise_cluster_panel(
    x: np.ndarray,
    y: np.ndarray,
    cluster_labels: list[str],
    *,
    cluster_order: list[str],
    x_title: str | None,
    y_title: str | None,
    add_ellipse: bool,
    row_ids: list[int] | None,
    show_legend: bool,
    size: int,
) -> alt.LayerChart | alt.Chart:
    d: dict[str, Any] = {"x": x.tolist(), "y": y.tolist(), "Cluster": cluster_labels}
    if row_ids is not None and len(row_ids) == x.size:
        d["_row_id"] = row_ids
    df = pl.DataFrame(d)

    color_enc = alt.Color(
        "Cluster:N",
        sort=cluster_order,
        legend=alt.Legend(title="Cluster") if show_legend else None,
    )
    pts = (
        alt.Chart(df)
        .mark_circle(size=30 if size < 200 else 50, opacity=0.75, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
            y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=False)),
            color=color_enc,
        )
    )
    if not add_ellipse:
        return pts.properties(width=size, height=size)

    cl_arr = np.array(cluster_labels, dtype=object)
    ell_rows: list[dict[str, Any]] = []
    theta = np.linspace(0.0, 2.0 * np.pi, 49)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    chi2_scale = float(np.sqrt(5.9915))  # 95% 2-df chi-square radius

    for cname in cluster_order:
        mask = cl_arr == cname
        if int(np.sum(mask)) < 3:
            continue
        pts_c = np.column_stack([x[mask], y[mask]])
        cov = np.cov(pts_c, rowvar=False)
        if not np.all(np.isfinite(cov)):
            continue
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-10)
        mean_c = np.mean(pts_c, axis=0)
        ell = mean_c[:, None] + eigvecs @ (np.sqrt(eigvals)[:, None] * chi2_scale * circle)
        for idx in range(theta.size):
            ell_rows.append(
                {"x": float(ell[0, idx]), "y": float(ell[1, idx]), "Cluster": cname, "Order": idx}
            )

    if not ell_rows:
        return pts.properties(width=size, height=size)

    ell_layer = (
        alt.Chart(pl.DataFrame(ell_rows))
        .mark_line(strokeWidth=1.4, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
            y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=False)),
            color=color_enc,
            order=alt.Order("Order:Q"),
        )
    )
    return (
        alt.layer(pts, ell_layer)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=size, height=size)
    )


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    *,
    n_clusters: int | None = None,
    truncate_p: int = 40,
) -> alt.LayerChart | alt.Chart:
    """Clean Vega-Lite v6 dendrogram from a SciPy hierarchical linkage matrix."""
    n_leaves = linkage_matrix.shape[0] + 1
    trunc_kwargs: dict[str, Any] = {}
    if n_leaves > truncate_p:
        trunc_kwargs = {"truncate_mode": "lastp", "p": truncate_p}

    ddata = scipy_dendrogram(linkage_matrix, no_plot=True, **trunc_kwargs)
    icoord = ddata["icoord"]
    dcoord = ddata["dcoord"]

    seg_rows: list[dict[str, Any]] = []
    for xs, ys in zip(icoord, dcoord):
        # Each U-shaped link has 3 segments: (0->1), (1->2), (2->3)
        for a, b in ((0, 1), (1, 2), (2, 3)):
            seg_rows.append({"x": float(xs[a]), "y": float(ys[a]), "x2": float(xs[b]), "y2": float(ys[b])})

    df = pl.DataFrame(seg_rows)
    base = (
        alt.Chart(df)
        .mark_rule(strokeWidth=1.4, clip=True)
        .encode(
            x=alt.X("x:Q", title="Observations", axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("y:Q", title="Height / Distance"),
            x2=alt.X2("x2:Q"),
            y2=alt.Y2("y2:Q"),
        )
    )
    if n_clusters is not None and 2 <= n_clusters <= linkage_matrix.shape[0]:
        cut_h = 0.5 * (
            float(linkage_matrix[-n_clusters + 1, 2]) + float(linkage_matrix[-n_clusters, 2])
        )
        cut_df = pl.DataFrame({"h": [cut_h]})
        cut_rule = (
            alt.Chart(cut_df)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
            .encode(y=alt.Y("h:Q", title="Height / Distance"))
        )
        return alt.layer(base, cut_rule).properties(width=460, height=300)

    return base.properties(width=460, height=300)
