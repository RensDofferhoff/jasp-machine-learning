"""Workspace-native trained model serialization for NEO JASP Machine Learning.

Replaces Classic R's `saveRDS`/`readRDS` + `FileSelector` with a sandbox-safe,
self-contained 1-row Polars/Arrow workspace dataset (`report.output_dataset`)
that travels inside `.jasp` files and feeds directly into `mlPrediction`'s
`"model"` dataset slot.
"""

from __future__ import annotations

import base64
import json
import math
import pickle
import zlib
from dataclasses import dataclass, field
from typing import Any, Literal

import blake3
import numpy as np
import polars as pl

import jasp
from jasp_stats import safe_mean_and_std

JASP_ML_FORMAT = "jasp-ml-model-v1"
_MAX_BACKGROUND_ROWS = 100


@dataclass
class TrainedModelArtifact:
    """Self-contained trained ML model bundle."""

    task: Literal["regression", "classification"]
    method: str
    target_name: str
    n_train: int
    scaled: bool
    feature_schema: dict[str, Any]
    estimator: Any
    class_levels: list[str] = field(default_factory=list)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    background_rows: list[dict[str, Any]] = field(default_factory=list)
    estimator_kind: str = "sklearn"


def fit_feature_schema(
    df_train: pl.DataFrame,
    raw_names: list[str],
    *,
    categorical_flags: list[bool],
    factor_levels_map: dict[str, list[str]],
    scale_variables: bool,
    drop_first: bool = False,
) -> dict[str, Any]:
    """Fit scaling & one-hot encoding metadata on the training set only."""
    numeric_means: dict[str, float] = {}
    numeric_stds: dict[str, float] = {}
    categories: dict[str, list[str]] = {}
    encoded_names: list[str] = []
    col_groups: list[list[int]] = []

    col_idx = 0
    for name, is_cat in zip(raw_names, categorical_flags):
        if is_cat:
            lvls = list(factor_levels_map.get(name, []))
            if not lvls:
                seen: list[str] = []
                for s in jasp.series_to_factor_labels(df_train.get_column(name)):
                    if s is not None and s not in seen:
                        seen.append(s)
                lvls = seen
            categories[name] = lvls
            used_lvls = lvls[1:] if (drop_first and len(lvls) > 1) else lvls
            group: list[int] = []
            for lv in used_lvls:
                encoded_names.append(f"{name} ({lv})")
                group.append(col_idx)
                col_idx += 1
            col_groups.append(group)
        else:
            vals = jasp.series_to_numeric(df_train.get_column(name)).fill_null(float("nan")).to_numpy()
            finite = vals[np.isfinite(vals)]
            if scale_variables and finite.size > 0:
                mean, std = safe_mean_and_std(finite, ddof=1)
                if not math.isfinite(std) or std <= 1e-12:
                    std = 1.0
                numeric_means[name] = mean
                numeric_stds[name] = std
            encoded_names.append(name)
            col_groups.append([col_idx])
            col_idx += 1

    return {
        "raw_names": list(raw_names),
        "is_categorical": list(categorical_flags),
        "categories": categories,
        "scaled": bool(scale_variables),
        "drop_first": bool(drop_first),
        "numeric_means": numeric_means,
        "numeric_stds": numeric_stds,
        "encoded_feature_names": encoded_names,
        "feature_col_groups": col_groups,
    }


def transform_raw_dataframe(
    df_raw: pl.DataFrame,
    feature_schema: dict[str, Any],
) -> np.ndarray:
    """Transform a raw Polars DataFrame (with decoded display column names) into a float64 matrix."""
    raw_names: list[str] = feature_schema["raw_names"]
    is_cat_flags: list[bool] = feature_schema["is_categorical"]
    categories: dict[str, list[str]] = feature_schema["categories"]
    scaled: bool = bool(feature_schema.get("scaled", False))
    drop_first: bool = bool(feature_schema.get("drop_first", False))
    numeric_means: dict[str, float] = feature_schema.get("numeric_means", {})
    numeric_stds: dict[str, float] = feature_schema.get("numeric_stds", {})

    n = df_raw.height
    blocks: list[np.ndarray] = []

    for name, is_cat in zip(raw_names, is_cat_flags):
        if name not in df_raw.columns:
            raise KeyError(f"Required feature '{name}' is missing from dataset.")
        if is_cat:
            lvls = categories.get(name, [])
            used_lvls = lvls[1:] if (drop_first and len(lvls) > 1) else lvls
            col_vals = ["" if v is None else v for v in jasp.series_to_factor_labels(df_raw.get_column(name))]
            if not used_lvls:
                continue
            mat = np.zeros((n, len(used_lvls)), dtype=np.float64)
            lvl_to_idx = {lv: k for k, lv in enumerate(used_lvls)}
            for i, val in enumerate(col_vals):
                k = lvl_to_idx.get(val)
                if k is not None:
                    mat[i, k] = 1.0
            blocks.append(mat)
        else:
            arr = jasp.series_to_numeric(df_raw.get_column(name)).fill_null(float("nan")).to_numpy().astype(np.float64, copy=True)
            if scaled and name in numeric_means:
                arr = (arr - float(numeric_means[name])) / float(numeric_stds.get(name, 1.0))
            blocks.append(arr.reshape(-1, 1))

    if not blocks:
        return np.zeros((n, 0), dtype=np.float64)
    return np.hstack(blocks)


def sample_background_rows(
    df_train_raw: pl.DataFrame,
    raw_names: list[str],
    *,
    max_rows: int = _MAX_BACKGROUND_ROWS,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Sample up to `max_rows` raw training rows for additive explanations in `mlPrediction`."""
    sub = df_train_raw.select(raw_names)
    if sub.height > max_rows:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(sub.height, size=max_rows, replace=False).tolist())
        sub = sub[idx]
    return sub.to_dicts()


def predict_from_estimator(
    estimator: Any,
    X_enc: np.ndarray,
    *,
    task: Literal["regression", "classification"],
    class_levels: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run prediction on an encoded matrix, returning `(hard_preds, probs_or_none)`."""
    if X_enc.shape[0] == 0:
        if task == "regression":
            return np.zeros(0, dtype=np.float64), None
        k = len(class_levels or [])
        return np.array([], dtype=object), np.zeros((0, k), dtype=np.float64)

    if task == "regression":
        preds = np.asarray(estimator.predict(X_enc), dtype=np.float64).ravel()
        return preds, None

    levels = list(class_levels or [])
    n = X_enc.shape[0]
    k = len(levels)

    # Obtain class probability matrix aligned with `levels`
    probs = np.zeros((n, k), dtype=np.float64)
    est_classes = list(getattr(estimator, "classes_", list(range(k))))

    if hasattr(estimator, "predict_proba"):
        raw_p = np.asarray(estimator.predict_proba(X_enc), dtype=np.float64)
        if raw_p.ndim == 1:
            raw_p = np.column_stack([1.0 - raw_p, raw_p])
        for src_i, cls_val in enumerate(est_classes):
            dst_i = _resolve_class_index(cls_val, levels)
            if 0 <= dst_i < k and src_i < raw_p.shape[1]:
                probs[:, dst_i] = raw_p[:, src_i]
    elif hasattr(estimator, "decision_function"):
        dec = np.asarray(estimator.decision_function(X_enc), dtype=np.float64)
        if dec.ndim == 1:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(dec, -40.0, 40.0)))
            raw_p = np.column_stack([1.0 - p1, p1])
            for src_i, cls_val in enumerate(est_classes[:2]):
                dst_i = _resolve_class_index(cls_val, levels)
                if 0 <= dst_i < k:
                    probs[:, dst_i] = raw_p[:, src_i]
        else:
            shifted = dec - np.max(dec, axis=1, keepdims=True)
            exp_d = np.exp(np.clip(shifted, -40.0, 40.0))
            raw_p = exp_d / np.maximum(np.sum(exp_d, axis=1, keepdims=True), 1e-15)
            for src_i, cls_val in enumerate(est_classes):
                dst_i = _resolve_class_index(cls_val, levels)
                if 0 <= dst_i < k and src_i < raw_p.shape[1]:
                    probs[:, dst_i] = raw_p[:, src_i]
    else:
        raw_pred = estimator.predict(X_enc)
        for i, v in enumerate(raw_pred):
            dst_i = _resolve_class_index(v, levels)
            if 0 <= dst_i < k:
                probs[i, dst_i] = 1.0

    row_sums = np.sum(probs, axis=1, keepdims=True)
    valid_rows = row_sums.ravel() > 0
    if np.any(valid_rows):
        probs[valid_rows] = probs[valid_rows] / row_sums[valid_rows]
    if np.any(~valid_rows) and k > 0:
        probs[~valid_rows] = 1.0 / k

    # Hard predictions: prefer estimator.predict when available and consistent, else argmax(probs)
    try:
        raw_hard = estimator.predict(X_enc)
        hard = np.empty(n, dtype=object)
        for i, v in enumerate(raw_hard):
            idx = _resolve_class_index(v, levels)
            hard[i] = levels[idx] if 0 <= idx < k else str(v)
    except Exception:
        best_idx = np.argmax(probs, axis=1)
        hard = np.array([levels[int(i)] for i in best_idx], dtype=object)

    return hard, probs


def _resolve_class_index(cls_val: Any, levels: list[str]) -> int:
    if isinstance(cls_val, (int, np.integer)):
        idx = int(cls_val)
        if 0 <= idx < len(levels):
            return idx
    s = str(cls_val)
    try:
        return levels.index(s)
    except ValueError:
        return -1


def format_hyperparameters(hp: dict[str, Any]) -> str:
    if not hp:
        return "Default"
    parts: list[str] = []
    for k, v in hp.items():
        if v is None:
            continue
        if isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts) if parts else "Default"


def serialize_model_to_dataframe(artifact: TrainedModelArtifact) -> pl.DataFrame:
    """Serialize a `TrainedModelArtifact` into a 1-row workspace Polars DataFrame.

    Human-readable summary columns are placed first (columns 0..5) so the NEO
    Results `DatasetOutputNode` preview card shows clean metadata rather than
    encoded payload strings.
    """
    payload_obj = {
        "format": JASP_ML_FORMAT,
        "task": artifact.task,
        "method": artifact.method,
        "target_name": artifact.target_name,
        "class_levels": list(artifact.class_levels),
        "n_train": int(artifact.n_train),
        "scaled": bool(artifact.scaled),
        "hyperparameters": dict(artifact.hyperparameters),
        "feature_schema": artifact.feature_schema,
        "estimator": artifact.estimator,
        "background_rows": artifact.background_rows,
        "estimator_kind": artifact.estimator_kind,
    }
    raw_bytes = zlib.compress(pickle.dumps(payload_obj, protocol=5), level=6)
    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    checksum = blake3.blake3(raw_bytes).hexdigest()

    raw_names: list[str] = artifact.feature_schema.get("raw_names", [])
    return pl.DataFrame(
        {
            "Task": [artifact.task.capitalize()],
            "Method": [artifact.method],
            "Target": [artifact.target_name],
            "n_train": [int(artifact.n_train)],
            "Features": [", ".join(raw_names)],
            "Scaled": ["Yes" if artifact.scaled else "No"],
            "Hyperparameters": [format_hyperparameters(artifact.hyperparameters)],
            "jasp_ml_format": [JASP_ML_FORMAT],
            "jasp_ml_checksum": [checksum],
            "jasp_ml_metadata": [
                json.dumps(
                    {
                        "task": artifact.task,
                        "method": artifact.method,
                        "target": artifact.target_name,
                        "features": raw_names,
                        "class_levels": artifact.class_levels,
                    }
                )
            ],
            "jasp_ml_payload": [b64_str],
        }
    )


def is_trained_model_dataset(dataset: jasp.Dataset | None) -> bool:
    """Quickly check whether a `jasp.Dataset` holds a serialized JASP ML trained model."""
    if dataset is None:
        return False
    disp_names = {dataset.display_name(c) for c in dataset.columns}
    return {"jasp_ml_format", "jasp_ml_checksum", "jasp_ml_payload"}.issubset(disp_names)


def deserialize_model_from_dataset(dataset: jasp.Dataset) -> TrainedModelArtifact:
    """Load and validate a `TrainedModelArtifact` from a workspace dataset."""
    df = dataset.to_polars(display_names=True)
    required = {"jasp_ml_format", "jasp_ml_checksum", "jasp_ml_payload"}
    if not required.issubset(set(df.columns)) or df.height < 1:
        raise ValueError(
            "The selected 'Trained model' dataset does not contain a JASP Machine Learning model. "
            "Enable 'Save trained model to workspace' in any supervised regression or classification analysis first."
        )

    fmt = str(df.get_column("jasp_ml_format")[0] or "")
    if fmt != JASP_ML_FORMAT:
        raise ValueError(
            f"Unsupported trained model format '{fmt}' (expected '{JASP_ML_FORMAT}')."
        )

    checksum = str(df.get_column("jasp_ml_checksum")[0] or "")
    b64_str = str(df.get_column("jasp_ml_payload")[0] or "")
    try:
        raw_bytes = base64.b64decode(b64_str.encode("ascii"))
    except Exception as exc:
        raise ValueError(f"Trained model payload could not be decoded: {exc}") from exc

    actual_checksum = blake3.blake3(raw_bytes).hexdigest()
    if actual_checksum != checksum:
        raise ValueError(
            "Trained model integrity check failed (checksum mismatch). Please re-export the trained model."
        )

    try:
        obj = pickle.loads(zlib.decompress(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Trained model payload could not be restored: {exc}") from exc

    return TrainedModelArtifact(
        task=obj["task"],
        method=obj["method"],
        target_name=obj["target_name"],
        n_train=int(obj["n_train"]),
        scaled=bool(obj["scaled"]),
        feature_schema=obj["feature_schema"],
        estimator=obj["estimator"],
        class_levels=list(obj.get("class_levels") or []),
        hyperparameters=dict(obj.get("hyperparameters") or {}),
        background_rows=list(obj.get("background_rows") or []),
        estimator_kind=str(obj.get("estimator_kind") or "sklearn"),
    )


def emit_trained_model_dataset(
    report: jasp.Report,
    artifact: TrainedModelArtifact,
    *,
    custom_title: str = "",
) -> None:
    """Emit the trained model as a live NEO workspace dataset (zero host disk I/O)."""
    df = serialize_model_to_dataframe(artifact)
    default_title = f"{artifact.method} ({artifact.target_name})"
    title = custom_title.strip() or default_title
    raw_names: list[str] = artifact.feature_schema.get("raw_names", [])
    report.output_dataset(
        "trained_model",
        title=title,
        data=df,
        column_types={
            "Task": "nominal",
            "Method": "nominal",
            "Target": "nominal",
            "n_train": "scale",
            "Features": "nominal",
            "Scaled": "nominal",
            "Hyperparameters": "nominal",
            "jasp_ml_format": "nominal",
            "jasp_ml_checksum": "nominal",
            "jasp_ml_metadata": "nominal",
            "jasp_ml_payload": "nominal",
        },
        description=(
            f"Trained {artifact.method} {artifact.task} model for '{artifact.target_name}' "
            f"({len(raw_names)} features, n_train={artifact.n_train}). "
            "Bind this dataset to the 'Trained model' slot in Prediction to score new data."
        ),
        commit="auto",
        preview_rows=1,
        preview_cols=6,
    )
