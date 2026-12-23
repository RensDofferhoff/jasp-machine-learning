"""Multi-dataset `mlPrediction` analysis for NEO JASP Machine Learning."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp

from ._common import (
    coerce_single_str,
    coerce_str_list,
    compute_additive_explanations,
    unwrap_qml,
)
from ._model_artifact import (
    TrainedModelArtifact,
    deserialize_model_from_dataset,
    is_trained_model_dataset,
    predict_from_estimator,
    transform_raw_dataframe,
)


# ---------------------------------------------------------------------------
# Options Model (covers all mlPrediction.qml + ExportResults.qml controls)
# ---------------------------------------------------------------------------


class MLPredictionOptions(BaseModel):
    """Options for multi-dataset `mlPrediction`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    predictors: list[str] = Field(default_factory=list, alias="predictors")
    predictions_table: bool = Field(default=True, alias="predictionsTable")
    from_index: int = Field(default=1, alias="fromIndex")
    to_index: int = Field(default=20, alias="toIndex")
    predictions_table_features: bool = Field(default=False, alias="predictionsTableFeatures")
    table_shap: bool = Field(default=False, alias="tableShap")

    # ExportResults.qml controls
    add_predictions: bool = Field(default=False, alias="addPredictions")
    predictions_column: str = Field(default="", alias="predictionsColumn")
    add_probabilities: bool = Field(default=False, alias="addProbabilities")
    add_soft_memberships: bool = Field(default=False, alias="addSoftMemberships")
    soft_memberships_column: str = Field(default="", alias="softMembershipsColumn")
    add_tsne_coordinates: bool = Field(default=False, alias="addTsneCoordinates")
    tsne_coordinates_column: str = Field(default="", alias="tsneCoordinatesColumn")
    save_model: bool = Field(default=False, alias="saveModel")
    save_model_title: str = Field(default="", alias="saveModelTitle")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_all(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        if "predictors" in out:
            out["predictors"] = coerce_str_list(out["predictors"])
        for key in (
            "predictionsColumn",
            "softMembershipsColumn",
            "tsneCoordinatesColumn",
            "saveModelTitle",
        ):
            if key in out:
                out[key] = coerce_single_str(out[key])
        return out


# ---------------------------------------------------------------------------
# Summary Table & Scoring Helpers
# ---------------------------------------------------------------------------


_KNOWN_HP_COLUMNS: list[tuple[str, str, str]] = [
    # (canonical_key, display_label, table_type)
    ("Trees", "Trees", "int"),
    ("Shrinkage", "Shrinkage", "number"),
    ("Features per split", "Features per split", "int"),
    ("Nearest Neighbors", "Nearest Neighbors", "int"),
    ("Linear Discriminants", "Linear Discriminants", "int"),
    ("λ", "λ", "number"),
    ("Lambda", "λ", "number"),
    ("Family", "Family", "string"),
    ("Link", "Link", "string"),
    ("Complexity penalty", "Complexity penalty", "number"),
    ("Violation cost", "Violation cost", "number"),
    ("Smoothing", "Smoothing", "number"),
    ("Hidden Layers", "Hidden Layers", "int"),
    ("Nodes", "Nodes", "int"),
]


def _make_footnotes(notes: list[str] | None, prefix: str = "fn") -> list[jasp.Footnote]:
    if not notes:
        return []
    return [jasp.Footnote(id=f"{prefix}_{i}", text=str(t)) for i, t in enumerate(notes) if t]


def _clean_num(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _add_loaded_model_summary_table(
    report: jasp.Report,
    artifact: TrainedModelArtifact,
    *,
    n_new: int | None,
    missing_features: list[str],
    unused_features: list[str],
) -> None:
    """Emit the `Loaded Model` summary table matching Classic `mlPrediction.R`."""
    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="method", label="Method", type="string")
    ]
    row: dict[str, Any] = {"method": artifact.method}

    hp = artifact.hyperparameters or {}
    used_hp_labels: set[str] = set()
    hp_col_idx = 0

    for hp_key, label, col_type in _KNOWN_HP_COLUMNS:
        if hp_key in hp and hp[hp_key] is not None and label not in used_hp_labels:
            ckey = f"hp_{hp_col_idx}"
            hp_col_idx += 1
            used_hp_labels.add(label)
            cols.append(jasp.TableColumn(key=ckey, label=label, type=col_type))  # type: ignore[arg-type]
            raw_v = hp[hp_key]
            if col_type == "int":
                row[ckey] = int(round(float(raw_v)))
            elif col_type == "number":
                row[ckey] = _clean_num(raw_v)
            else:
                row[ckey] = str(raw_v)

    cols.append(jasp.TableColumn(key="n_train", label="n(Train)", type="int"))
    cols.append(jasp.TableColumn(key="n_new", label="n(New)", type="int"))
    row["n_train"] = int(artifact.n_train)
    row["n_new"] = int(n_new) if n_new is not None else None

    footnotes: list[str] = [
        (
            "The features in the new data are scaled the same as those in the training set."
            if artifact.scaled
            else "The features in the new data are unscaled, consistent with the training set."
        )
    ]
    if missing_features:
        footnotes.append(
            "The trained model is not applied because the following features are missing: "
            + ", ".join(missing_features)
            + "."
        )
    if unused_features:
        footnotes.append(
            "The following features are unused because they are not a feature variable in the trained model: "
            + ", ".join(unused_features)
            + "."
        )

    purpose = artifact.task.capitalize()
    report.table(
        "model_summary",
        title=f"Loaded Model: {purpose}",
        columns=cols,
        rows=[row],
        footnotes=_make_footnotes(footnotes, "loaded_model"),
    )


@jasp.step(cache="auto")
def _step_score_new_data(
    model_ds: jasp.Dataset,
    raw_df_new: pl.DataFrame,
) -> dict[str, Any]:
    """Cached scoring step keyed on model dataset hash + cleaned new-data Polars frame."""
    artifact = deserialize_model_from_dataset(model_ds)
    X_new = transform_raw_dataframe(raw_df_new, artifact.feature_schema)
    hard_preds, probs = predict_from_estimator(
        artifact.estimator,
        X_new,
        task=artifact.task,
        class_levels=artifact.class_levels,
    )
    return {
        "hard_preds": hard_preds,
        "probs": probs,
    }


def _extract_complete_new_data(
    data_ds: jasp.Dataset,
    matched_tokens: list[str],
    req_names: list[str],
    is_categorical: list[bool],
) -> tuple[pl.DataFrame, np.ndarray]:
    """Select matched columns, decode display names, and listwise-exclude missing values."""
    sub = data_ds.select(matched_tokens)
    df = sub.to_polars()
    raw_rids = sub.base_row_ids()
    base_rids = (
        np.arange(df.height, dtype=np.int64)
        if raw_rids is None
        else np.asarray(raw_rids, dtype=np.int64)
    )
    n_total = df.height
    mask = np.ones(n_total, dtype=bool)
    raw_cols: dict[str, list[Any]] = {}

    for tok, disp, is_cat in zip(matched_tokens, req_names, is_categorical):
        ser = df.get_column(tok)
        if is_cat:
            vals = ser.to_list()
            mask &= np.array([v is not None and str(v) != "" for v in vals], dtype=bool)
            raw_cols[disp] = ["" if v is None else str(v) for v in vals]
        else:
            vals_f = ser.cast(pl.Float64).to_numpy()
            mask &= np.isfinite(vals_f)
            raw_cols[disp] = vals_f.tolist()

    keep = np.flatnonzero(mask)
    raw_df_new = pl.DataFrame({k: [v[int(i)] for i in keep] for k, v in raw_cols.items()})
    return raw_df_new, base_rids[keep]


# ---------------------------------------------------------------------------
# Multi-Dataset Prediction Analysis
# ---------------------------------------------------------------------------


@jasp.analysis("mlPrediction")
def ml_prediction(
    datasets: dict[str, jasp.Dataset], opts: MLPredictionOptions
) -> jasp.Report:
    """Apply a workspace-saved trained ML model to a new dataset."""
    report = jasp.Report()
    data_ds = datasets.get("data")
    model_ds = datasets.get("model")

    # Smart slot validation
    if not is_trained_model_dataset(model_ds):
        if is_trained_model_dataset(data_ds):
            assert data_ds is not None
            try:
                artifact = deserialize_model_from_dataset(data_ds)
                req_names = list(artifact.feature_schema.get("raw_names", []))
                _add_loaded_model_summary_table(
                    report,
                    artifact,
                    n_new=None,
                    missing_features=req_names,
                    unused_features=[],
                )
            except ValueError:
                pass
            report.callout(
                "missing_model",
                "The dataset currently bound to 'New data' is a trained model, while 'Trained model' "
                "is missing or not a trained model. Please bind the saved model dataset to the "
                "'Trained model' slot and bind your new observations to the 'New data' slot.",
                level="info",
                title="Bind Trained Model to 'Trained model' Slot",
            )
            return report

        report.callout(
            "missing_model",
            "No trained model dataset is bound to the 'Trained model' slot. Enable "
            "'Save trained model to workspace' in any supervised Regression or Classification "
            "analysis, then bind the saved model dataset to the 'Trained model' slot.",
            level="info",
            title="Trained Model Required",
        )
        report.table(
            "model_summary",
            title="Loaded Model",
            columns=[jasp.TableColumn(key="method", label="Method", type="string")],
            rows=[],
        )
        return report

    assert model_ds is not None
    try:
        artifact = deserialize_model_from_dataset(model_ds)
    except ValueError as exc:
        report.callout("invalid_model", str(exc), level="error", title="Invalid Trained Model")
        return report

    req_names: list[str] = list(artifact.feature_schema.get("raw_names", []))
    is_cat_flags: list[bool] = list(artifact.feature_schema.get("is_categorical", []))

    if data_ds is None:
        _add_loaded_model_summary_table(
            report,
            artifact,
            n_new=None,
            missing_features=req_names,
            unused_features=[],
        )
        report.callout(
            "missing_data",
            "Bind a dataset containing the new observations to the 'New data' slot and select "
            f"the required features: {', '.join(req_names)}.",
            level="info",
            title="New Data Required",
        )
        return report

    # Match selected predictors by decoded display name to training schema
    sel_tokens = [c for c in opts.predictors if c and c in data_ds.columns]
    disp_to_tok: dict[str, str] = {}
    sel_disps: list[str] = []
    for tok in sel_tokens:
        dname = data_ds.display_name(tok)
        sel_disps.append(dname)
        if dname not in disp_to_tok:
            disp_to_tok[dname] = tok

    missing_features = [name for name in req_names if name not in disp_to_tok]
    req_set = set(req_names)
    unused_features = [dname for dname in sel_disps if dname not in req_set]

    if not sel_tokens or missing_features:
        _add_loaded_model_summary_table(
            report,
            artifact,
            n_new=None,
            missing_features=missing_features,
            unused_features=unused_features,
        )
        if opts.predictions_table:
            report.table(
                "predictions_table",
                title="Predictions for New Data",
                columns=[
                    jasp.TableColumn(key="case", label="Case", type="int"),
                    jasp.TableColumn(
                        key="predicted",
                        label="Predicted",
                        type="string" if artifact.task == "classification" else "number",
                    ),
                ],
                rows=[],
            )
        return report

    matched_tokens = [disp_to_tok[name] for name in req_names]
    raw_df_new, complete_rids = _extract_complete_new_data(
        data_ds, matched_tokens, req_names, is_cat_flags
    )

    n_new = raw_df_new.height
    _add_loaded_model_summary_table(
        report,
        artifact,
        n_new=n_new,
        missing_features=[],
        unused_features=unused_features,
    )

    if n_new == 0:
        report.callout(
            "no_complete_rows",
            "No complete observations remain in 'New data' after listwise exclusion of missing values.",
            level="warning",
            title="No Complete Cases",
        )
        return report

    scored = _step_score_new_data(model_ds, raw_df_new)
    hard_preds: np.ndarray = scored["hard_preds"]
    probs: np.ndarray | None = scored["probs"]

    # Predictions table
    if opts.predictions_table:
        start = max(1, min(int(opts.from_index), n_new))
        end = max(start, min(int(opts.to_index), n_new))
        end = min(end, start + 499)

        cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="case", label="Case", type="int"),
            jasp.TableColumn(
                key="predicted",
                label="Predicted",
                type="string" if artifact.task == "classification" else "number",
            ),
        ]
        if opts.predictions_table_features:
            for j, (fname, is_cat) in enumerate(zip(req_names, is_cat_flags)):
                cols.append(
                    jasp.TableColumn(
                        key=f"f_{j}",
                        label=fname,
                        type="string" if is_cat else "number",
                    )
                )

        pred_rows: list[dict[str, Any]] = []
        for case_1idx in range(start, end + 1):
            i0 = case_1idx - 1
            pred_val: Any = (
                str(hard_preds[i0])
                if artifact.task == "classification"
                else _clean_num(hard_preds[i0])
            )
            r: dict[str, Any] = {"case": case_1idx, "predicted": pred_val}
            if opts.predictions_table_features:
                row_vals = raw_df_new.row(i0, named=True)
                for j, (fname, is_cat) in enumerate(zip(req_names, is_cat_flags)):
                    val = row_vals[fname]
                    r[f"f_{j}"] = str(val) if is_cat else _clean_num(val)
            pred_rows.append(r)

        report.table(
            "predictions_table",
            title="Predictions for New Data",
            columns=cols,
            rows=pred_rows,
        )

    # Additive explanations table using saved background rows
    if opts.table_shap:
        bg_notes: list[str] = []
        if artifact.background_rows:
            bg_df = pl.DataFrame(artifact.background_rows).select(req_names)
        else:
            bg_df = raw_df_new[: min(100, n_new)]
            bg_notes.append(
                "Training background rows were not stored in the model; new data rows were used as background."
            )

        shap_rows = compute_additive_explanations(
            artifact.estimator,
            bg_df,
            raw_df_new,
            artifact.feature_schema,
            task=artifact.task,
            class_levels=artifact.class_levels,
            from_index=opts.from_index,
            to_index=min(opts.to_index, opts.from_index + 19),
        )
        shap_cols = [
            jasp.TableColumn(key="case", label="Case", type="int"),
            jasp.TableColumn(
                key="predicted",
                label="Predicted",
                type="string" if artifact.task == "classification" else "number",
            ),
            jasp.TableColumn(key="base", label="Base", type="number"),
        ] + [
            jasp.TableColumn(key=f"f_{j}", label=fname, type="number")
            for j, fname in enumerate(req_names)
        ]
        bg_notes.insert(
            0,
            "Displayed values represent additive feature contributions relative to the base prediction without features (column 'Base').",
        )
        report.table(
            "explain_predictions",
            title="Additive Explanations for Predictions of New Data",
            columns=shap_cols,
            rows=shap_rows,
            footnotes=_make_footnotes(bg_notes, "shap_pred"),
        )

    # Exports targeting the `"data"` slot
    if opts.add_predictions and opts.predictions_column.strip():
        col_name = opts.predictions_column.strip()
        rids = complete_rids.tolist()
        if artifact.task == "regression":
            report.output_column(
                "predictions",
                name=col_name,
                values=[float(v) for v in hard_preds],
                target="data",
                row_ids=rids,
                column_type="scale",
                description=f"Predicted {artifact.target_name} from {artifact.method}.",
            )
        else:
            report.output_column(
                "predictions",
                name=col_name,
                values=[str(v) for v in hard_preds],
                target="data",
                row_ids=rids,
                column_type="nominal",
                levels=artifact.class_levels,
                description=f"Predicted {artifact.target_name} class from {artifact.method}.",
            )
            if opts.add_probabilities and probs is not None:
                for c_idx, cname in enumerate(artifact.class_levels):
                    report.output_column(
                        f"prob_{c_idx}",
                        name=f"{col_name}_{cname}",
                        values=[float(v) for v in probs[:, c_idx]],
                        target="data",
                        row_ids=rids,
                        column_type="scale",
                        description=f"Predicted probability for class '{cname}' ({artifact.method}).",
                    )

    return report


__all__ = ["MLPredictionOptions", "ml_prediction"]
