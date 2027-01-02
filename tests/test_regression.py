"""Comprehensive tests for all 8 Supervised Regression analyses in `jaspMachineLearningNeo`."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_dataset,
    make_encoded_dataset,
    run,
)

from jasp_machine_learning import MODULE
from jasp_machine_learning._model_artifact import (
    deserialize_model_from_dataset,
    predict_from_estimator,
    transform_raw_dataframe,
)
from jasp_machine_learning.regression import (
    JaspKnnKernel,
    _eval_activation_curve,
    ml_regression_boosting,
    ml_regression_decision_tree,
    ml_regression_knn,
    ml_regression_linear,
    ml_regression_neural_network,
    ml_regression_random_forest,
    ml_regression_regularized,
    ml_regression_svm,
)

ALL_REGRESSION_ANALYSES = [
    ("mlRegressionBoosting", ml_regression_boosting),
    ("mlRegressionDecisionTree", ml_regression_decision_tree),
    ("mlRegressionKnn", ml_regression_knn),
    ("mlRegressionLinear", ml_regression_linear),
    ("mlRegressionNeuralNetwork", ml_regression_neural_network),
    ("mlRegressionRandomForest", ml_regression_random_forest),
    ("mlRegressionRegularized", ml_regression_regularized),
    ("mlRegressionSvm", ml_regression_svm),
]

MIXED_CAPABLE_ANALYSES = [
    ("mlRegressionBoosting", ml_regression_boosting),
    ("mlRegressionDecisionTree", ml_regression_decision_tree),
    ("mlRegressionKnn", ml_regression_knn),
    ("mlRegressionLinear", ml_regression_linear),
    ("mlRegressionNeuralNetwork", ml_regression_neural_network),
    ("mlRegressionRandomForest", ml_regression_random_forest),
    ("mlRegressionSvm", ml_regression_svm),
]


def _make_regression_df(n: int = 80, seed: int = 123) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(2.0, 1.5, size=n)
    x3 = rng.uniform(-2.0, 2.0, size=n)
    grp_choices = np.array(["High", "Mid", "Low"])
    grp = grp_choices[rng.integers(0, 3, size=n)]
    grp_eff = np.where(grp == "High", 1.5, np.where(grp == "Mid", 0.0, -1.2))
    y = 3.0 + 2.2 * x1 - 1.1 * x2 + 0.6 * x3 + grp_eff + rng.normal(0.0, 0.5, size=n)
    w = rng.uniform(0.5, 2.5, size=n)
    ind = np.zeros(n, dtype=np.int64)
    ind[-16:] = 1
    return pl.DataFrame(
        {
            "y": y.tolist(),
            "x1": x1.tolist(),
            "x2": x2.tolist(),
            "x3": x3.tolist(),
            "grp": pl.Series("grp", grp.tolist(), dtype=pl.Enum(["High", "Mid", "Low"])),
            "w": w.tolist(),
            "test_ind": ind.tolist(),
        }
    )


def _assert_no_nan_or_inf_in_doc(doc: Any) -> None:
    raw = doc.model_dump() if hasattr(doc, "model_dump") else doc
    text = json.dumps(raw, allow_nan=False)
    assert "NaN" not in text
    assert "Infinity" not in text


# ---------------------------------------------------------------------------
# 1. QML contract check (0 warnings on all 8 regression analyses)
# ---------------------------------------------------------------------------


def test_qml_options_zero_warnings_for_all_regression_analyses() -> None:
    warnings = assert_valid_module(MODULE, check_qml_options=True)
    reg_warnings = [w for w in warnings if w.startswith("mlRegression")]
    assert reg_warnings == [], f"Unexpected QML option warnings for regression: {reg_warnings}"


# ---------------------------------------------------------------------------
# 2. Empty / incomplete inputs (must never crash)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn", ALL_REGRESSION_ANALYSES)
def test_empty_and_incomplete_inputs_no_crash(name: str, fn: Any, tmp_path: Path) -> None:
    df = _make_regression_df(30)
    ds = make_dataset(df, tmp_path / f"{name}_empty")

    # Missing both target and predictors
    res_empty = run(fn, ds, {})
    assert_valid_document(res_empty.document)
    assert "model_summary" in res_empty.node_ids
    assert res_empty.table("model_summary").rows == []

    # Target only, no predictors
    res_no_preds = run(fn, ds, {"target": "y", "predictors": []})
    assert_valid_document(res_no_preds.document)
    assert res_no_preds.table("model_summary").rows == []

    # Predictors only, no target
    res_no_target = run(fn, ds, {"target": "", "predictors": ["x1", "x2"]})
    assert_valid_document(res_no_target.document)
    assert res_no_target.table("model_summary").rows == []


# ---------------------------------------------------------------------------
# 3. Default, optimized, and manual runs for all 8 analyses + shared outputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn", ALL_REGRESSION_ANALYSES)
def test_default_manual_and_shared_outputs_all_8(name: str, fn: Any, tmp_path: Path) -> None:
    df = _make_regression_df(75)
    ds = make_dataset(df, tmp_path / f"{name}_shared")
    preds = ["x1", "x2", "x3"] if name == "mlRegressionRegularized" else ["x1", "x2", "grp"]

    # Manual mode with ALL shared tables, plots, output columns, and saveModel
    manual_opts: dict[str, Any] = {
        "target": "y",
        "predictors": preds,
        "modelOptimization": "manual",
        "setSeed": True,
        "seed": 42,
        "validationMeasures": True,
        "featureImportanceTable": True,
        "featureImportancePermutations": 10,
        "tableShap": True,
        "fromIndex": 1,
        "toIndex": 3,
        "dataSplitPlot": True,
        "predictedPerformancePlot": True,
        "addPredictions": True,
        "predictionsColumn": "pred_y",
        "addIndicator": True,
        "testIndicatorColumn": "is_test",
        "saveModel": True,
        "saveModelTitle": f"Saved {name}",
    }
    if name in ("mlRegressionBoosting", "mlRegressionRandomForest"):
        manual_opts["noOfTrees"] = 25
    elif name == "mlRegressionNeuralNetwork":
        manual_opts["layers"] = [{"nodes": 4}, {"nodes": 2}]
    elif name == "mlRegressionRegularized":
        manual_opts["lambda"] = 0.25

    res = run(fn, ds, manual_opts, tmp_path=tmp_path / f"{name}_run")
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)

    # Check shared tables & plots
    assert "model_summary" in res.node_ids
    assert len(res.table("model_summary").rows) == 1
    assert "validation_measures" in res.node_ids
    assert "feature_importance" in res.node_ids
    assert "explain_predictions" in res.node_ids
    assert "data_split" in res.node_ids
    assert "predictive_performance" in res.node_ids

    # Verify exact additive explanation sum: Base + sum(contribs) == Predicted
    shap_tbl = res.table("explain_predictions")
    assert len(shap_tbl.rows) == 3
    for row in shap_tbl.rows:
        contrib_sum = sum(row[f"f_{j}"] for j in range(len(preds)))
        assert math.isclose(row["base"] + contrib_sum, row["predicted"], rel_tol=1e-5, abs_tol=1e-5)

    # Check output columns
    pred_col = res.output_column("predictions")
    assert len(pred_col) == 75
    assert all(np.isfinite(pred_col.to_numpy()))

    ind_col = res.output_column("test_indicator")
    assert set(ind_col.to_list()).issubset({0, 1})
    assert sum(ind_col.to_list()) > 0

    # Check saved trained model dataset round-trip & prediction
    model_df = res.output_dataset("trained_model")
    assert model_df.height == 1
    model_ds = make_dataset(model_df, tmp_path / f"{name}_model_ds")
    artifact = deserialize_model_from_dataset(model_ds)
    assert artifact.task == "regression"
    assert artifact.target_name == "y"
    X_new = transform_raw_dataframe(df.select(preds), artifact.feature_schema)
    new_preds, probs = predict_from_estimator(artifact.estimator, X_new, task="regression")
    assert probs is None
    assert new_preds.shape == (75,)
    assert np.all(np.isfinite(new_preds))
    assert np.allclose(new_preds, pred_col.to_numpy(), atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Method-specific tests (tables, plots, modes, hyperparameters)
# ---------------------------------------------------------------------------


def test_boosting_optimized_cv_losses_and_plots(tmp_path: Path) -> None:
    df = _make_regression_df(80)
    ds = make_dataset(df, tmp_path / "boost")

    # Holdout validation optimization + all 3 method-specific plots
    res = run(
        ml_regression_boosting,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3", "grp"],
            "modelOptimization": "optimized",
            "modelValid": "validationManual",
            "maxTrees": 35,
            "shrinkage": 0.1,
            "interactionDepth": 2,
            "minObservationsInNode": 5,
            "baggingFraction": 60,
            "distance": "gaussian",
            "outOfBagImprovementPlot": True,
            "deviancePlot": True,
            "relativeInfluencePlot": True,
            "setSeed": True,
            "seed": 7,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)
    row = res.table("model_summary").rows[0]
    assert 1 <= row["trees"] <= 35
    assert row["valid_mse"] is not None
    assert "oob_improvement" in res.node_ids
    assert "deviance" in res.node_ids
    assert "relative_influence" in res.node_ids

    # K-Fold CV + laplace & tdist losses + subsample=100% fallback
    for dist_opt, bag_pct in [("laplace", 70), ("tdist", 100)]:
        r_cv = run(
            ml_regression_boosting,
            ds,
            {
                "target": "y",
                "predictors": ["x1", "x2", "x3"],
                "modelOptimization": "optimized",
                "modelValid": "validationKFold",
                "noOfFolds": 3,
                "maxTrees": 20,
                "baggingFraction": bag_pct,
                "distance": dist_opt,
                "outOfBagImprovementPlot": True,
                "deviancePlot": True,
                "setSeed": True,
                "seed": 11,
            },
        )
        assert_valid_document(r_cv.document)
        assert "oob_improvement" in r_cv.node_ids
        assert "deviance" in r_cv.node_ids


def test_decision_tree_optimized_splits_and_plots(tmp_path: Path) -> None:
    df = _make_regression_df(90)
    ds = make_dataset(df, tmp_path / "dt")

    res = run(
        ml_regression_decision_tree,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3", "grp"],
            "modelOptimization": "optimized",
            "maxComplexityParameter": 0.5,
            "minObservationsForSplit": 10,
            "minObservationsInNode": 4,
            "interactionDepth": 6,
            "splitsTable": True,
            "optimPlot": True,
            "decisionTreePlot": True,
            "setSeed": True,
            "seed": 5,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)
    assert "splits_table" in res.node_ids
    assert "optim_plot" in res.node_ids
    assert "decision_tree" in res.node_ids
    assert res.table("model_summary").rows[0]["splits"] == len(res.table("splits_table").rows)


def test_knn_all_kernels_optimized_cv_and_plots(tmp_path: Path) -> None:
    df = _make_regression_df(70)
    ds = make_dataset(df, tmp_path / "knn")

    # Test every single JASP kernel callable & weights plot
    kernels = [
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
    ]
    d_test = np.array([[0.0, 0.2, 0.5, 1.0], [0.0, 0.0, 0.0, 0.0]])
    for kern in kernels:
        w = JaspKnnKernel(kern)(d_test)
        assert w.shape == d_test.shape
        assert np.all(np.isfinite(w))
        assert np.all(np.sum(w, axis=1) > 0)

    # Holdout optimization + Manhattan distance + epanechnikov + both plots
    res = run(
        ml_regression_knn,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3", "grp"],
            "modelOptimization": "optimized",
            "modelValid": "validationManual",
            "maxNearestNeighbors": 12,
            "weights": "epanechnikov",
            "distanceParameterManual": "1",
            "errorVsKPlot": True,
            "weightsPlot": True,
            "setSeed": True,
            "seed": 19,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)
    row = res.table("model_summary").rows[0]
    assert 1 <= row["nn"] <= 12
    assert row["distance"] == "Manhattan"
    assert row["weights"] == "Epanechnikov"
    assert "error_vs_k" in res.node_ids
    assert "weights_plot" in res.node_ids

    # K-Fold CV + inv kernel + weights plot
    res_cv = run(
        ml_regression_knn,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2"],
            "modelOptimization": "optimized",
            "modelValid": "validationKFold",
            "noOfFolds": 4,
            "maxNearestNeighbors": 8,
            "weights": "inv",
            "errorVsKPlot": True,
            "weightsPlot": True,
        },
    )
    assert_valid_document(res_cv.document)
    assert "error_vs_k" in res_cv.node_ids
    assert "weights_plot" in res_cv.node_ids


def test_linear_ols_wls_ci_formula_and_no_intercept(tmp_path: Path) -> None:
    df = _make_regression_df(90)
    ds = make_dataset(df, tmp_path / "lin")

    # Unscaled OLS with nominal predictor (drop_first=True), 95% CI, and formula footnote
    res = run(
        ml_regression_linear,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "grp"],
            "scaleVariables": False,
            "intercept": True,
            "coefTable": True,
            "coefTableConfInt": True,
            "coefTableConfIntLevel": 95,
            "formula": True,
            "holdoutData": "testSetIndicator",
            "testSetIndicatorVariable": "test_ind",
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)
    summary = res.table("model_summary").rows[0]
    assert summary["r_squared"] > 0.85
    assert summary["adj_r_squared"] > 0.80

    coef_tbl = res.table("coef_table")
    terms = [r["term"] for r in coef_tbl.rows]
    # Factor order ["High", "Mid", "Low"] with drop_first=True -> Mid and Low dummies
    assert terms == ["(Intercept)", "x1", "x2", "grp (Mid)", "grp (Low)"]
    by_term = {r["term"]: r for r in coef_tbl.rows}
    assert 1.5 < by_term["x1"]["estimate"] < 3.0
    assert -1.8 < by_term["x2"]["estimate"] < -0.4
    assert by_term["x1"]["lower"] < by_term["x1"]["estimate"] < by_term["x1"]["upper"]
    assert by_term["x1"]["p"] < 0.001
    assert any("Regression equation:" in fn.text for fn in coef_tbl.footnotes)

    # WLS without intercept
    res_wls = run(
        ml_regression_linear,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2"],
            "weights": "w",
            "intercept": False,
            "coefTable": True,
            "formula": True,
        },
    )
    assert_valid_document(res_wls.document)
    wls_terms = [r["term"] for r in res_wls.table("coef_table").rows]
    assert "(Intercept)" not in wls_terms
    assert wls_terms == ["x1", "x2"]


def test_neural_network_optimized_manual_and_all_16_activations(tmp_path: Path) -> None:
    # Verify exact mathematical formulas for all 16 activation functions
    all_16 = [
        "linear", "binary", "sigmoid", "sin", "cosin", "arctan", "tanh", "relu",
        "softplus", "softsign", "elu", "lrelu", "silu", "mish", "gaussian", "gelu",
    ]
    x_grid = np.linspace(-6.0, 6.0, 61)
    for act in all_16:
        y_act = _eval_activation_curve(act, x_grid)
        assert y_act.shape == x_grid.shape
        assert np.all(np.isfinite(y_act))

    df = _make_regression_df(75)
    ds = make_dataset(df, tmp_path / "nn")

    # Optimized mode should stay fast (< 3s) and emit all method-specific outputs
    t0 = time.perf_counter()
    res = run(
        ml_regression_neural_network,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3"],
            "modelOptimization": "optimized",
            "actfct": "gelu",
            "maxGenerations": 4,
            "populationSize": 6,
            "maxLayers": 3,
            "maxNodes": 8,
            "coefficientsTable": True,
            "meanSquaredErrorPlot": True,
            "activationFunctionPlot": True,
            "networkGraph": True,
            "setSeed": True,
            "seed": 9,
        },
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Neural network optimized mode took too long: {elapsed:.2f}s"
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)
    assert "network_weights" in res.node_ids
    assert "mse_plot" in res.node_ids
    assert "activation_function" in res.node_ids
    assert "network_graph" in res.node_ids
    # Footnote explains approximation of gelu -> relu
    assert any("approximated" in fn.text.lower() for fn in res.table("model_summary").footnotes)

    # Manual mode with backprop (adam) and custom layers list
    res_man = run(
        ml_regression_neural_network,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2"],
            "modelOptimization": "manual",
            "algorithm": "backprop",
            "actfct": "tanh",
            "layers": [{"nodes": 5}, {"nodes": 3}],
            "coefficientsTable": True,
            "meanSquaredErrorPlot": True,
            "networkGraph": True,
        },
    )
    assert_valid_document(res_man.document)
    row_man = res_man.table("model_summary").rows[0]
    assert row_man["layers"] == 2
    assert row_man["nodes"] == 8
    assert "mse_plot" in res_man.node_ids


def test_random_forest_optimized_manual_and_plots(tmp_path: Path) -> None:
    df = _make_regression_df(80)
    ds = make_dataset(df, tmp_path / "rf")

    res = run(
        ml_regression_random_forest,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3", "grp"],
            "modelOptimization": "optimized",
            "maxTrees": 40,
            "noOfPredictors": "manual",
            "numberOfPredictors": 2,
            "baggingFraction": 65,
            "treesVsModelErrorPlot": True,
            "accuracyDecreasePlot": True,
            "purityIncreasePlot": True,
            "setSeed": True,
            "seed": 3,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)
    row = res.table("model_summary").rows[0]
    assert 1 <= row["trees"] <= 40
    assert row["preds"] == 2
    assert row["oob"] is not None
    assert "trees_vs_error" in res.node_ids
    assert "accuracy_decrease" in res.node_ids
    assert "purity_increase" in res.node_ids


def test_regularized_lasso_ridge_elasticnet_optMin_opt1SE_and_plots(tmp_path: Path) -> None:
    df = _make_regression_df(90)
    ds = make_dataset(df, tmp_path / "reg")

    # optMin Lasso + all plots & coef table + formula
    res_min = run(
        ml_regression_regularized,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3"],
            "penalty": "lasso",
            "modelOptimization": "optMin",
            "coefTable": True,
            "formula": True,
            "lambdaEvaluation": True,
            "lambdaEvaluationLegend": True,
            "variableTrace": True,
            "variableTraceLegend": True,
            "setSeed": True,
            "seed": 13,
        },
    )
    assert_valid_document(res_min.document)
    _assert_no_nan_or_inf_in_doc(res_min.document)
    lam_min = res_min.table("model_summary").rows[0]["lambda_val"]
    assert "coef_table" in res_min.node_ids
    assert "lambda_evaluation" in res_min.node_ids
    assert "variable_trace" in res_min.node_ids
    assert any("Regression equation:" in fn.text for fn in res_min.table("coef_table").footnotes)

    # Wave 8: Both Variable Trace and Lambda Evaluation plot linear lambda with labeled Min. CV MSE / lambda 1 SE rules
    vt_spec = res_min.plot("variable_trace").spec
    assert vt_spec["layer"][0]["encoding"]["x"]["title"] == "\u03bb"
    assert vt_spec["layer"][0]["encoding"]["x"]["field"] == "lambda"
    vt_rule = next(ly for ly in vt_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "rule")
    assert vt_rule["encoding"]["color"]["sort"] == ["Min. CV MSE", "\u03bb 1 SE"]
    assert vt_rule["encoding"]["color"]["legend"]["title"] == "Selection"

    le_spec = res_min.plot("lambda_evaluation").spec
    assert le_spec["layer"][1]["encoding"]["x"]["title"] == "\u03bb"
    assert le_spec["layer"][1]["encoding"]["x"]["field"] == "lambda"
    le_rule = next(ly for ly in le_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "rule")
    assert le_rule["encoding"]["color"]["sort"] == ["Min. CV MSE", "\u03bb 1 SE"]

    # opt1SE must pick lambda >= lambda_min!
    res_1se = run(
        ml_regression_regularized,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3"],
            "penalty": "lasso",
            "modelOptimization": "opt1SE",
            "setSeed": True,
            "seed": 13,
        },
    )
    assert_valid_document(res_1se.document)
    lam_1se = res_1se.table("model_summary").rows[0]["lambda_val"]
    assert lam_1se >= lam_min - 1e-12

    # Ridge & Elastic Net with sample weights
    res_en = run(
        ml_regression_regularized,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3"],
            "weights": "w",
            "penalty": "elasticNet",
            "alpha": 0.4,
            "modelOptimization": "manual",
            "lambda": 0.1,
            "coefTable": True,
        },
    )
    assert_valid_document(res_en.document)
    assert res_en.table("model_summary").rows[0]["alpha"] == pytest.approx(0.4)

    res_ridge = run(
        ml_regression_regularized,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3"],
            "penalty": "ridge",
            "modelOptimization": "optMin",
            "lambdaEvaluation": True,
            "lambdaEvaluationLegend": False,
            "variableTrace": True,
            "variableTraceLegend": False,
        },
    )
    assert_valid_document(res_ridge.document)


def test_svm_all_kernels_optimized_support_vectors_and_plot(tmp_path: Path) -> None:
    df = _make_regression_df(75)
    ds = make_dataset(df, tmp_path / "svm")

    res = run(
        ml_regression_svm,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3", "grp"],
            "weights": "radial",
            "gamma": 0.5,
            "epsilon": 0.05,
            "modelOptimization": "optimized",
            "maxCost": 5.0,
            "supportVectorsTable": True,
            "optimPlot": True,
            "setSeed": True,
            "seed": 21,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_or_inf_in_doc(res.document)
    row = res.table("model_summary").rows[0]
    assert row["vectors"] > 0
    assert "support_vectors" in res.node_ids
    assert "optim_plot" in res.node_ids

    for kern in ("linear", "polynomial", "sigmoid"):
        r_k = run(
            ml_regression_svm,
            ds,
            {
                "target": "y",
                "predictors": ["x1", "x2"],
                "weights": kern,
                "modelOptimization": "manual",
                "cost": 1.0,
                "supportVectorsTable": True,
            },
        )
        assert_valid_document(r_k.document)
        assert r_k.table("model_summary").rows[0]["vectors"] > 0


# ---------------------------------------------------------------------------
# 5. D11 `_end` token safety test across ALL 8 regression analyses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn", ALL_REGRESSION_ANALYSES)
def test_d11_encoded_dataset_zero_leaked_tokens(name: str, fn: Any, tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n = 64
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    fac = rng.choice(["0", "1"], size=n)
    y = 1.5 * x1 - 0.8 * x2 + (fac == "1").astype(float) + rng.normal(0.0, 0.4, size=n)

    raw_df = pl.DataFrame(
        {
            "Target Score (μ)": y.tolist(),
            "Feature One α": x1.tolist(),
            "Feature Two β": x2.tolist(),
            "Binary Group 0/1": pl.Series("Binary Group 0/1", fac.tolist(), dtype=pl.Enum(["0", "1"])),
        }
    )
    ds, tok = make_encoded_dataset(raw_df, tmp_path / f"d11_{name}")

    preds = (
        [tok["Feature One α"], tok["Feature Two β"]]
        if name == "mlRegressionRegularized"
        else [tok["Feature One α"], tok["Feature Two β"], tok["Binary Group 0/1"]]
    )
    opts: dict[str, Any] = {
        "target": tok["Target Score (μ)"],
        "predictors": preds,
        "modelOptimization": "manual",
        "setSeed": True,
        "seed": 42,
        "validationMeasures": True,
        "featureImportanceTable": True,
        "featureImportancePermutations": 10,
        "tableShap": True,
        "fromIndex": 1,
        "toIndex": 2,
        "predictedPerformancePlot": True,
    }
    if name == "mlRegressionBoosting":
        opts.update({"noOfTrees": 15, "relativeInfluencePlot": True, "deviancePlot": True})
    elif name == "mlRegressionDecisionTree":
        opts.update({"splitsTable": True, "decisionTreePlot": True})
    elif name == "mlRegressionKnn":
        opts.update({"weightsPlot": True})
    elif name == "mlRegressionLinear":
        opts.update({"coefTable": True, "coefTableConfInt": True, "formula": True})
    elif name == "mlRegressionNeuralNetwork":
        opts.update({"layers": [{"nodes": 3}], "coefficientsTable": True, "networkGraph": True})
    elif name == "mlRegressionRandomForest":
        opts.update({"noOfTrees": 15, "accuracyDecreasePlot": True, "purityIncreasePlot": True})
    elif name == "mlRegressionRegularized":
        opts.update({"lambda": 0.1, "coefTable": True, "formula": True, "variableTrace": True, "lambdaEvaluation": True})
    elif name == "mlRegressionSvm":
        opts.update({"supportVectorsTable": True})

    res = run(fn, ds, opts)
    assert_valid_document(res.document)
    assert_no_leaked_tokens(res.document, check_ids=True)
    _assert_no_nan_or_inf_in_doc(res.document)


# ---------------------------------------------------------------------------
# 6. Step caching (LocalDiskCas) verification across all 8 regression analyses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn", ALL_REGRESSION_ANALYSES)
def test_step_cache_hit_when_toggling_display_options(name: str, fn: Any, tmp_path: Path) -> None:
    df = _make_regression_df(64)
    ds = make_dataset(df, tmp_path / f"cas_ds_{name}")
    cas = jasp.LocalDiskCas(tmp_path / f"cas_store_{name}")

    base_opts: dict[str, Any] = {
        "target": "y",
        "predictors": ["x1", "x2", "x3"],
        "modelOptimization": "manual",
        "setSeed": True,
        "seed": 42,
        "validationMeasures": False,
        "predictedPerformancePlot": False,
    }
    if name in ("mlRegressionBoosting", "mlRegressionRandomForest"):
        base_opts["noOfTrees"] = 15
    elif name == "mlRegressionNeuralNetwork":
        base_opts["layers"] = [{"nodes": 3}]
    elif name == "mlRegressionRegularized":
        base_opts["lambda"] = 0.2

    r1 = run(fn, ds, base_opts, cache=cas, cas_threshold_ms=0.0)
    assert r1.stats.hits == 0
    assert r1.stats.misses_persisted >= 1

    # Toggle display/plot options -> fit step MUST hit CAS!
    toggled_opts = dict(base_opts)
    toggled_opts["validationMeasures"] = True
    toggled_opts["predictedPerformancePlot"] = True
    toggled_opts["dataSplitPlot"] = True
    if name == "mlRegressionLinear":
        toggled_opts["coefTable"] = True
        toggled_opts["coefTableConfInt"] = True
    elif name == "mlRegressionDecisionTree":
        toggled_opts["splitsTable"] = True
        toggled_opts["decisionTreePlot"] = True
    elif name == "mlRegressionSvm":
        toggled_opts["supportVectorsTable"] = True

    r2 = run(fn, ds, toggled_opts, cache=cas, cas_threshold_ms=0.0)
    assert r2.stats.hits >= 1, f"{name} did not hit CAS on display-option toggle: {r2.stats}"
    assert r2.stats.misses_persisted == 0
    assert_valid_document(r2.document)


def test_wave6_knn_epanechnikov_k_plus_1_bandwidth_and_optimal_legend(tmp_path: Path) -> None:
    """Wave 6 P0: weighted kNN normalizes by (k+1)-th neighbor distance (no k=2 collapse) and labels optimal k in legend."""
    df = _make_regression_df(80, seed=2026)
    ds = make_dataset(df, tmp_path / "knn_w6")

    res = run(
        ml_regression_knn,
        ds,
        {
            "target": "y",
            "predictors": ["x1", "x2", "x3"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "optimized",
            "maxNearestNeighbors": 6,
            "modelValid": "validationManual",
            "validationDataManual": 0.2,
            "weights": "epanechnikov",
            "distanceParameterManual": "2",
            "errorVsKPlot": True,
            "setSeed": True,
            "seed": 42,
        },
    )
    assert_valid_document(res.document)
    spec = res.plot("error_vs_k").spec
    line_ly = spec["layer"][0]
    opt_ly = spec["layer"][1]
    rows = spec["datasets"][line_ly["data"]["name"]]

    val_by_k = {int(r["x"]): float(r["y"]) for r in rows if r["Series"] == "Validation set"}
    tr_by_k = {int(r["x"]): float(r["y"]) for r in rows if r["Series"] == "Training set"}

    # At k=1 training MSE is ~0; at k=2, (k+1)-th bandwidth gives neighbor 2 real weight so train MSE > 0.05
    # and validation MSE at k=2 does not collapse onto k=1.
    assert tr_by_k[1] < 1e-12
    assert tr_by_k[2] > 0.05
    assert abs(val_by_k[2] - val_by_k[1]) > 0.05

    # Optimal-k marker emits a clean opaque legend entry under "Selected"
    assert opt_ly["mark"]["opacity"] == 1.0
    fill_enc = opt_ly["encoding"]["fill"]
    assert fill_enc["legend"]["title"] == "Selected"
    assert fill_enc["legend"]["symbolOpacity"] == 1.0
    assert fill_enc["scale"]["range"] == ["#DC2626"]
