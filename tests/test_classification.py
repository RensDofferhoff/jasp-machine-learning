"""Comprehensive tests for all 9 Supervised Classification analyses and multi-dataset `mlPrediction`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import Ridge

import jasp
import jasp.testing as jt
from jasp.cache import LocalDiskCas
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    make_dataset,
    make_encoded_dataset,
)

from jasp_machine_learning import MODULE
from jasp_machine_learning._model_artifact import (
    TrainedModelArtifact,
    fit_feature_schema,
    serialize_model_to_dataframe,
)
from jasp_machine_learning.classification import (
    ml_classification_boosting,
    ml_classification_decision_tree,
    ml_classification_knn,
    ml_classification_lda,
    ml_classification_logistic_multinomial,
    ml_classification_naive_bayes,
    ml_classification_neural_network,
    ml_classification_random_forest,
    ml_classification_svm,
)
from jasp_machine_learning.prediction import ml_prediction


# ---------------------------------------------------------------------------
# Fixtures: deterministic, well-separated binary, 3-class, mixed, & new datasets
# ---------------------------------------------------------------------------


def _make_binary_df(n: int = 90, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n0 = n // 2
    n1 = n - n0
    x1 = np.concatenate([rng.normal(-1.4, 0.8, n0), rng.normal(1.4, 0.8, n1)])
    x2 = np.concatenate([rng.normal(-1.0, 0.9, n0), rng.normal(1.1, 0.9, n1)])
    x3 = rng.normal(0.0, 1.0, n)
    cat = [
        ("Low" if rng.random() < 0.75 else "High") if i < n0 else ("High" if rng.random() < 0.75 else "Low")
        for i in range(n)
    ]
    y = ["Negative"] * n0 + ["Positive"] * n1
    # Holdout indicator: last 20% in each class
    ind = [1 if (i % 5 == 0) else 0 for i in range(n)]
    return pl.DataFrame(
        {
            "y": pl.Series("y", y, dtype=pl.Enum(["Negative", "Positive"])),
            "x1": x1.tolist(),
            "x2": x2.tolist(),
            "x3": x3.tolist(),
            "cat": pl.Series("cat", cat, dtype=pl.Enum(["Low", "High"])),
            "holdout": ind,
        }
    )


def _make_multiclass_df(n: int = 120, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    per = n // 3
    centers = [(-1.8, -1.2, 0.5), (0.0, 1.8, -1.0), (1.8, -1.0, 1.2)]
    levels = ["Zebra", "Alpha", "Middle"]  # intentionally non-alphabetical
    xs1, xs2, xs3, cats, ys = [], [], [], [], []
    cat_opts = ["CatC", "CatA", "CatB"]
    for idx, (c1, c2, c3) in enumerate(centers):
        xs1.extend(rng.normal(c1, 0.65, per).tolist())
        xs2.extend(rng.normal(c2, 0.65, per).tolist())
        xs3.extend(rng.normal(c3, 0.75, per).tolist())
        cats.extend(
            [cat_opts[idx] if rng.random() < 0.7 else cat_opts[(idx + 1) % 3] for _ in range(per)]
        )
        ys.extend([levels[idx]] * per)
    return pl.DataFrame(
        {
            "species": pl.Series("species", ys, dtype=pl.Enum(levels)),
            "x1": xs1,
            "x2": xs2,
            "x3": xs3,
            "cat": pl.Series("cat", cats, dtype=pl.Enum(cat_opts)),
        }
    )


ALL_9_CLASSIFIERS = [
    ("boosting", ml_classification_boosting, {"noOfTrees": 20, "maxTrees": 20}),
    ("decision_tree", ml_classification_decision_tree, {"minObservationsForSplit": 6, "minObservationsInNode": 2}),
    ("knn", ml_classification_knn, {"noOfNearestNeighbours": 5, "maxNearestNeighbors": 7}),
    ("lda", ml_classification_lda, {}),
    ("logistic", ml_classification_logistic_multinomial, {}),
    ("naive_bayes", ml_classification_naive_bayes, {}),
    (
        "neural_network",
        ml_classification_neural_network,
        {"layers": [{"nodes": 4}], "populationSize": 4, "maxGenerations": 2, "maxLayers": 2, "maxNodes": 5},
    ),
    ("random_forest", ml_classification_random_forest, {"noOfTrees": 25, "maxTrees": 25}),
    ("svm", ml_classification_svm, {"cost": 1.0, "maxCost": 2.0}),
]

OPTIMIZABLE_CLASSIFIERS = [
    item for item in ALL_9_CLASSIFIERS if item[0] not in ("lda", "logistic", "naive_bayes")
]


def _assert_no_nan_inf_in_json(doc: Any) -> None:
    raw = json.dumps(doc.model_dump(mode="json"), allow_nan=False)
    assert "NaN" not in raw and "Infinity" not in raw


# ---------------------------------------------------------------------------
# 1. All 9 Classification Analyses on Binary & 3-Class Datasets (Default / Manual / Optimized)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn,extra_opts", ALL_9_CLASSIFIERS)
def test_all_9_classifiers_binary_default(name: str, fn: Any, extra_opts: dict[str, Any]) -> None:
    df = _make_binary_df()
    opts = {
        "target": "y",
        "predictors": ["x1", "x2", "x3"],
        "setSeed": True,
        "seed": 123,
        **extra_opts,
    }
    res = jt.run(fn, df, opts)
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    tbl = res.table("model_summary")
    assert len(tbl.rows) == 1
    acc = tbl.rows[0]["test_acc"]
    assert acc is not None and 0.5 <= acc <= 1.0


@pytest.mark.parametrize("name,fn,extra_opts", ALL_9_CLASSIFIERS)
def test_all_9_classifiers_multiclass_manual(name: str, fn: Any, extra_opts: dict[str, Any]) -> None:
    df = _make_multiclass_df()
    opts = {
        "target": "species",
        "predictors": ["x1", "x2", "x3"],
        "modelOptimization": "manual",
        "manual": True,
        "setSeed": True,
        "seed": 123,
        "confusionTable": True,
        "classProportionsTable": True,
        "validationMeasures": True,
        **extra_opts,
    }
    res = jt.run(fn, df, opts)
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    # Verify non-alphabetical factor order preserved everywhere!
    expected_levels = ["Zebra", "Alpha", "Middle"]
    conf = res.table("confusion_matrix")
    assert [r["level"] for r in conf.rows] == expected_levels
    props = res.table("class_proportions")
    assert [r["level"] for r in props.rows] == expected_levels
    vm = res.table("validation_measures")
    assert [r["group"] for r in vm.rows] == expected_levels + ["Average / Total"]


@pytest.mark.parametrize("name,fn,extra_opts", OPTIMIZABLE_CLASSIFIERS)
def test_optimizable_classifiers_multiclass_optimized(
    name: str, fn: Any, extra_opts: dict[str, Any]
) -> None:
    df = _make_multiclass_df()
    opts = {
        "target": "species",
        "predictors": ["x1", "x2", "x3"],
        "modelOptimization": "optimized",
        "optimized": True,
        "setSeed": True,
        "seed": 42,
        **extra_opts,
    }
    res = jt.run(fn, df, opts)
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    tbl = res.table("model_summary")
    assert len(tbl.rows) == 1
    assert tbl.rows[0]["valid_acc"] is not None
    assert tbl.rows[0]["test_acc"] is not None


# ---------------------------------------------------------------------------
# 2. Method-Specific Tables, Plots, Variants, & Shared Classification Outputs
# ---------------------------------------------------------------------------


def test_shared_classification_tables_plots_and_exports() -> None:
    df = _make_binary_df()
    res = jt.run(
        ml_classification_random_forest,
        df,
        {
            "target": "y",
            "predictors": ["x1", "x2", "cat"],
            "modelOptimization": "manual",
            "noOfTrees": 20,
            "holdoutData": "testSetIndicator",
            "testSetIndicatorVariable": "holdout",
            "setSeed": True,
            "seed": 99,
            "confusionTable": True,
            "confusionProportions": True,
            "confusionTranspose": True,
            "classProportionsTable": True,
            "validationMeasures": True,
            "featureImportanceTable": True,
            "featureImportancePermutations": 5,
            "tableShap": True,
            "fromIndex": 1,
            "toIndex": 3,
            "dataSplitPlot": True,
            "rocCurve": True,
            "andrewsCurve": True,
            "decisionBoundary": True,
            "legendShown": True,
            "pointsShown": True,
            "addPredictions": True,
            "predictionsColumn": "rf_pred",
            "addProbabilities": True,
            "addIndicator": True,
            "testIndicatorColumn": "rf_split",
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    # Transposed confusion matrix with proportions
    conf = res.table("confusion_matrix")
    assert conf.rows[0]["axis"] == "Predicted"
    assert abs(sum(r["c_0"] + r["c_1"] for r in conf.rows) - 1.0) < 0.02

    assert res.table("class_proportions") is not None
    assert res.table("validation_measures") is not None
    assert len(res.table("feature_importance").rows) == 3
    assert len(res.table("explain_predictions").rows) == 3

    for pid in ("data_split", "roc_curve", "andrews_curve", "decision_boundary"):
        assert res.plot(pid) is not None

    # Exports
    preds = res.output_column("predictions")
    assert len(preds) == df.height
    p0 = res.output_column("prob_0")
    p1 = res.output_column("prob_1")
    assert np.allclose(p0.to_numpy() + p1.to_numpy(), 1.0, atol=1e-6)
    ind = res.output_column("test_indicator")
    assert set(ind.to_list()) == {0, 1}


def test_boosting_specific_plots_and_kfold() -> None:
    df = _make_multiclass_df()
    res = jt.run(
        ml_classification_boosting,
        df,
        {
            "target": "species",
            "predictors": ["x1", "x2", "x3", "cat"],
            "modelOptimization": "optimized",
            "modelValid": "validationKFold",
            "noOfFolds": 3,
            "maxTrees": 20,
            "shrinkage": 0.1,
            "interactionDepth": 2,
            "minObservationsInNode": 5,
            "baggingFraction": 60,
            "setSeed": True,
            "seed": 11,
            "outOfBagImprovementPlot": True,
            "deviancePlot": True,
            "relativeInfluencePlot": True,
        },
    )
    assert_valid_document(res.document)
    assert res.plot("oob_improvement") is not None
    assert res.plot("deviance") is not None
    assert res.plot("relative_influence") is not None


def test_decision_tree_splits_optim_and_tree_plot() -> None:
    df = _make_multiclass_df()
    for splits_only in (True, False):
        res = jt.run(
            ml_classification_decision_tree,
            df,
            {
                "target": "species",
                "predictors": ["x1", "x2", "x3"],
                "modelOptimization": "optimized",
                "minObservationsForSplit": 6,
                "minObservationsInNode": 2,
                "maxComplexityParameter": 0.3,
                "splitsTable": True,
                "splitsTreeTable": splits_only,
                "optimPlot": True,
                "decisionTreePlot": True,
                "setSeed": True,
                "seed": 17,
            },
        )
        assert_valid_document(res.document)
        assert res.table("splits_table") is not None
        assert res.plot("optim_plot") is not None
        assert res.plot("decision_tree_plot") is not None


@pytest.mark.parametrize(
    "kernel",
    [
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
    ],
)
def test_knn_all_10_kernels_and_plots(kernel: str) -> None:
    df = _make_binary_df(n=60)
    res = jt.run(
        ml_classification_knn,
        df,
        {
            "target": "y",
            "predictors": ["x1", "x2"],
            "modelOptimization": "optimized",
            "maxNearestNeighbors": 6,
            "weights": kernel,
            "distanceParameterManual": "1" if kernel in ("inv", "rank") else "2",
            "errorVsKPlot": True,
            "weightsPlot": True,
            "setSeed": True,
            "seed": 5,
        },
    )
    assert_valid_document(res.document)
    assert res.plot("error_vs_k") is not None
    assert res.plot("weights_plot") is not None


def test_knn_kfold_and_loo_validation() -> None:
    df = _make_binary_df(n=45)
    for mv in ("validationKFold", "validationLeaveOneOut"):
        res = jt.run(
            ml_classification_knn,
            df,
            {
                "target": "y",
                "predictors": ["x1", "x2"],
                "modelOptimization": "optimized",
                "modelValid": mv,
                "noOfFolds": 3,
                "maxNearestNeighbors": 5,
                "errorVsKPlot": True,
                "setSeed": True,
                "seed": 3,
            },
        )
        assert_valid_document(res.document)
        assert res.table("model_summary").rows[0]["valid_acc"] is not None
        assert res.plot("error_vs_k") is not None


@pytest.mark.parametrize("est_method", ["moment", "mle", "covMve", "t"])
def test_lda_all_methods_assumption_tables_and_matrix_plot(est_method: str) -> None:
    df = _make_multiclass_df()
    res = jt.run(
        ml_classification_lda,
        df,
        {
            "target": "species",
            "predictors": ["x1", "x2", "x3"],
            "estimationMethod": est_method,
            "coefficientsTable": True,
            "priorTable": True,
            "meanTable": True,
            "manovaTable": True,
            "boxTest": True,
            "multicolTable": True,
            "multinormalTable": True,
            "matrixPlot": True,
            "plotDensities": True,
            "plotStatistics": True,
            "decisionBoundary": True,
            "setSeed": True,
            "seed": 21,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    # 3 classes -> 2 LDs, Constant + 3 predictors = 4 rows
    coef = res.table("lda_coefficients")
    assert len(coef.rows) == 4
    assert coef.rows[0]["pred_level"] == "(Constant)"

    prior = res.table("lda_prior_posterior")
    assert [r["class_name"] for r in prior.rows] == ["Zebra", "Alpha", "Middle"]
    assert abs(sum(r["prior"] for r in prior.rows) - 1.0) < 1e-6

    means = res.table("lda_class_means")
    assert [r["class_name"] for r in means.rows] == ["Zebra", "Alpha", "Middle"]

    manova = res.table("lda_manova")
    assert len(manova.rows) == 4  # Overall Wilks' + 3 features
    assert manova.rows[0]["wilks"] is not None and 0.0 < manova.rows[0]["wilks"] < 1.0

    box = res.table("lda_box_m")
    assert len(box.rows) == 1
    assert box.rows[0]["chi2"] is not None and box.rows[0]["p"] is not None

    mc = res.table("lda_multicollinearity")
    assert len(mc.rows) == 3
    for r in mc.rows:
        assert 0.0 < r["tolerance"] <= 1.0 and r["vif"] >= 1.0

    mn = res.table("lda_multinormality")
    assert len(mn.rows) == 2
    assert all(r["p"] is not None for r in mn.rows)

    assert res.plot("lda_matrix") is not None


def test_lda_binary_matrix_plot_toggles() -> None:
    df = _make_binary_df()
    for pd, ps in [(True, False), (False, True)]:
        res = jt.run(
            ml_classification_lda,
            df,
            {
                "target": "y",
                "predictors": ["x1", "x2"],
                "matrixPlot": True,
                "plotDensities": pd,
                "plotStatistics": ps,
                "setSeed": True,
                "seed": 2,
            },
        )
        assert_valid_document(res.document)
        assert res.plot("lda_matrix") is not None


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog", "cauchit", "log"])
def test_logistic_binary_all_links_and_coefficients(link: str) -> None:
    df = _make_binary_df()
    res = jt.run(
        ml_classification_logistic_multinomial,
        df,
        {
            "target": "y",
            "predictors": ["x1", "x2", "cat"],
            "link": link,
            "intercept": True,
            "coefTable": True,
            "coefTableConfInt": True,
            "coefTableConfIntLevel": 95,
            "formula": True,
            "setSeed": True,
            "seed": 9,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    summary = res.table("model_summary")
    assert summary.rows[0]["family"] == "Binomial"
    coef = res.table("coef_table")
    assert len(coef.rows) == 4  # Intercept, x1, x2, cat (High)
    for r in coef.rows:
        assert r["estimate"] is not None
        assert r["se"] is not None and r["se"] > 0
        assert r["lower"] < r["estimate"] < r["upper"]
    assert any("Regression equation:" in fn.text for fn in coef.footnotes)


def test_logistic_multinomial_3class_and_no_intercept() -> None:
    df = _make_multiclass_df()
    res = jt.run(
        ml_classification_logistic_multinomial,
        df,
        {
            "target": "species",
            "predictors": ["x1", "x2", "cat"],
            "intercept": False,
            "coefTable": True,
            "coefTableConfInt": True,
            "coefTableConfIntLevel": 0.90,
            "formula": True,
            "setSeed": True,
            "seed": 15,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)
    assert res.table("model_summary").rows[0]["family"] == "Multinomial"
    coef = res.table("coef_table")
    # 2 non-reference classes * (2 numeric + 2 dummy levels for 3-level cat with drop_first=True) = 8 rows
    assert len(coef.rows) == 8
    assert any("Reference class: Middle" in fn.text for fn in coef.footnotes)
    assert any("Regression equation:" in fn.text for fn in coef.footnotes)


def test_naive_bayes_mixed_and_posterior_tables() -> None:
    df = _make_multiclass_df()
    res = jt.run(
        ml_classification_naive_bayes,
        df,
        {
            "target": "species",
            "predictors": ["x1", "x2", "cat"],
            "smoothingParameter": 1.0,
            "tablePosterior": True,
            "setSeed": True,
            "seed": 4,
        },
    )
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    # Numeric feature posterior table
    t0 = res.table("posterior_feature_0")
    assert [r["level"] for r in t0.rows] == ["Zebra", "Alpha", "Middle"]
    assert all(r["mean"] is not None and r["sd"] is not None for r in t0.rows)

    # Categorical feature posterior table (rows sum to 1.0 with Laplace smoothing)
    t2 = res.table("posterior_feature_2")
    assert [r["level"] for r in t2.rows] == ["Zebra", "Alpha", "Middle"]
    for r in t2.rows:
        s = r["cat_0"] + r["cat_1"] + r["cat_2"]
        assert abs(s - 1.0) < 1e-6


@pytest.mark.parametrize(
    "actfct",
    [
        "linear",
        "binary",
        "sigmoid",
        "sin",
        "cosin",
        "arctan",
        "tanh",
        "relu",
        "softplus",
        "softsign",
        "elu",
        "lrelu",
        "silu",
        "mish",
        "gaussian",
        "gelu",
    ],
)
def test_neural_network_all_16_activations_and_outputs(actfct: str) -> None:
    df = _make_binary_df(n=50)
    res = jt.run(
        ml_classification_neural_network,
        df,
        {
            "target": "y",
            "predictors": ["x1", "x2"],
            "modelOptimization": "manual",
            "layers": [{"nodes": 3}, {"nodes": 2}],
            "actfct": actfct,
            "activationFunctionPlot": True,
            "coefficientsTable": actfct in ("sigmoid", "relu"),
            "networkGraph": actfct in ("sigmoid", "tanh"),
            "setSeed": True,
            "seed": 8,
        },
    )
    assert_valid_document(res.document)
    assert res.plot("activation_function") is not None
    if actfct in ("sigmoid", "relu"):
        assert len(res.table("network_weights").rows) > 0
    if actfct in ("sigmoid", "tanh"):
        assert res.plot("network_graph") is not None


def test_neural_network_optimized_plot() -> None:
    df = _make_multiclass_df(n=75)
    res = jt.run(
        ml_classification_neural_network,
        df,
        {
            "target": "species",
            "predictors": ["x1", "x2", "x3"],
            "modelOptimization": "optimized",
            "populationSize": 4,
            "maxGenerations": 2,
            "maxLayers": 2,
            "maxNodes": 5,
            "meanSquaredErrorPlot": True,
            "networkGraph": True,
            "coefficientsTable": True,
            "setSeed": True,
            "seed": 19,
        },
    )
    assert_valid_document(res.document)
    assert res.plot("nn_optim_plot") is not None
    assert res.plot("network_graph") is not None
    assert len(res.table("network_weights").rows) > 0


def test_random_forest_all_plots_and_manual_mtry() -> None:
    df = _make_multiclass_df()
    res = jt.run(
        ml_classification_random_forest,
        df,
        {
            "target": "species",
            "predictors": ["x1", "x2", "x3", "cat"],
            "modelOptimization": "optimized",
            "maxTrees": 30,
            "noOfPredictors": "manual",
            "numberOfPredictors": 2,
            "treesVsModelErrorPlot": True,
            "accuracyDecreasePlot": True,
            "purityIncreasePlot": True,
            "setSeed": True,
            "seed": 6,
        },
    )
    assert_valid_document(res.document)
    assert res.table("model_summary").rows[0]["oob"] is not None
    assert res.plot("oob_accuracy") is not None
    assert res.plot("accuracy_decrease") is not None
    assert res.plot("purity_increase") is not None


@pytest.mark.parametrize("kernel", ["linear", "radial", "polynomial", "sigmoid"])
def test_svm_all_kernels_support_vectors_and_optim_plot(kernel: str) -> None:
    df = _make_binary_df(n=60)
    res = jt.run(
        ml_classification_svm,
        df,
        {
            "target": "y",
            "predictors": ["x1", "x2"],
            "weights": kernel,
            "modelOptimization": "optimized",
            "maxCost": 2.0,
            "supportVectorsTable": True,
            "optimPlot": True,
            "setSeed": True,
            "seed": 12,
        },
    )
    assert_valid_document(res.document)
    assert len(res.table("support_vectors").rows) > 0
    assert res.plot("optim_plot") is not None


# ---------------------------------------------------------------------------
# 3. End-to-End `saveModel=True` -> Multi-Dataset `mlPrediction` Round-Trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "train_fn,train_opts",
    [
        (
            ml_classification_knn,
            {"modelOptimization": "manual", "noOfNearestNeighbours": 5, "weights": "epanechnikov"},
        ),
        (
            ml_classification_logistic_multinomial,
            {"link": "probit"},
        ),
        (
            ml_classification_naive_bayes,
            {"smoothingParameter": 1.0},
        ),
        (
            ml_classification_random_forest,
            {"modelOptimization": "manual", "noOfTrees": 20},
        ),
    ],
)
def test_save_model_to_ml_prediction_classification_roundtrip(
    train_fn: Any, train_opts: dict[str, Any], tmp_path: Path
) -> None:
    assert ml_prediction.__jasp_analysis__.input_mode == "multi"

    train_df = _make_binary_df(n=80, seed=10)
    train_res = jt.run(
        train_fn,
        train_df,
        {
            "target": "y",
            "predictors": ["x1", "x2", "cat"],
            "scaleVariables": True,
            "setSeed": True,
            "seed": 42,
            "saveModel": True,
            "saveModelTitle": "Saved Classifier",
            **train_opts,
        },
        tmp_path=tmp_path / "train",
    )
    assert_valid_document(train_res.document)
    model_df = train_res.output_dataset("trained_model")
    assert model_df.height == 1
    assert model_df["Task"][0] == "Classification"

    # New data with a missing value in row 2 and an extra unused column
    new_df = pl.DataFrame(
        {
            "x1": [-2.0, 2.0, None, -1.5, 1.8],
            "x2": [-1.5, 1.5, 0.0, -1.2, 1.3],
            "cat": ["Low", "High", "Low", "Low", "High"],
            "extra_unused": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )

    pred_res = jt.run(
        ml_prediction,
        {"data": new_df, "model": model_df},
        {
            "predictors": ["x1", "x2", "cat", "extra_unused"],
            "predictionsTable": True,
            "fromIndex": 1,
            "toIndex": 10,
            "predictionsTableFeatures": True,
            "tableShap": True,
            "addPredictions": True,
            "predictionsColumn": "new_class",
            "addProbabilities": True,
        },
        tmp_path=tmp_path / "predict",
        dataset_id="score-ds",
    )
    assert_valid_document(pred_res.document)
    _assert_no_nan_inf_in_json(pred_res.document)

    summary = pred_res.table("model_summary")
    assert summary.title == "Loaded Model: Classification"
    assert summary.rows[0]["n_new"] == 4  # 1 row excluded listwise
    assert any("unused" in fn.text.lower() and "extra_unused" in fn.text for fn in summary.footnotes)

    ptab = pred_res.table("predictions_table")
    assert len(ptab.rows) == 4
    assert all(r["predicted"] in ("Negative", "Positive") for r in ptab.rows)
    # Predictions table includes feature columns
    assert "f_0" in ptab.rows[0] and "f_2" in ptab.rows[0]

    # Additive explanations table
    shap_tab = pred_res.table("explain_predictions")
    assert len(shap_tab.rows) == 4

    # Verify sparse row_ids + target="data" on output columns!
    pred_frame = pred_res.output_column_frame("predictions")
    assert pred_frame["__row_id"].to_list() == [0, 1, 3, 4]
    p0 = pred_res.output_column("prob_0").to_numpy()
    p1 = pred_res.output_column("prob_1").to_numpy()
    assert np.allclose(p0 + p1, 1.0, atol=1e-6)

    # Confirm ColumnOutputNode targets the "data" slot dataset_id ("score-ds-data")
    col_nodes = [n for n in pred_res.document.nodes if getattr(n, "type", None) == "column_output"]
    assert len(col_nodes) == 3  # predictions + prob_0 + prob_1
    assert all(n.targetDatasetId == "score-ds-data" for n in col_nodes)


def test_ml_prediction_regression_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    raw_train = pl.DataFrame(
        {
            "feat_a": rng.normal(0.0, 1.0, 60).tolist(),
            "feat_b": rng.normal(2.0, 1.5, 60).tolist(),
        }
    )
    schema = fit_feature_schema(
        raw_train,
        ["feat_a", "feat_b"],
        categorical_flags=[False, False],
        factor_levels_map={},
        scale_variables=True,
    )
    from jasp_machine_learning._model_artifact import transform_raw_dataframe

    X_tr = transform_raw_dataframe(raw_train, schema)
    y_tr = 3.0 + 2.5 * raw_train["feat_a"].to_numpy() - 1.2 * raw_train["feat_b"].to_numpy()
    est = Ridge(alpha=0.1).fit(X_tr, y_tr)
    artifact = TrainedModelArtifact(
        task="regression",
        method="Regularized Linear Regression",
        target_name="score",
        n_train=60,
        scaled=True,
        feature_schema=schema,
        estimator=est,
        hyperparameters={"λ": 0.1},
        background_rows=raw_train.to_dicts(),
    )
    model_df = serialize_model_to_dataframe(artifact)

    new_df = pl.DataFrame(
        {
            "feat_a": [0.0, 1.0, -1.0, 2.0],
            "feat_b": [2.0, 2.0, 2.0, 0.5],
        }
    )
    res = jt.run(
        ml_prediction,
        {"data": new_df, "model": model_df},
        {
            "predictors": ["feat_a", "feat_b"],
            "predictionsTable": True,
            "fromIndex": 1,
            "toIndex": 4,
            "predictionsTableFeatures": True,
            "tableShap": True,
            "addPredictions": True,
            "predictionsColumn": "y_hat",
        },
        tmp_path=tmp_path,
        dataset_id="reg-score",
    )
    assert_valid_document(res.document)
    _assert_no_nan_inf_in_json(res.document)

    summary = res.table("model_summary")
    assert summary.title == "Loaded Model: Regression"
    assert summary.rows[0]["n_train"] == 60
    assert summary.rows[0]["n_new"] == 4

    ptab = res.table("predictions_table")
    expected = 3.0 + 2.5 * new_df["feat_a"].to_numpy() - 1.2 * new_df["feat_b"].to_numpy()
    actual = np.array([r["predicted"] for r in ptab.rows])
    assert np.allclose(actual, expected, atol=0.15)

    # Verify additive explanation identity: Base + sum(contribs) == Predicted
    shap_tab = res.table("explain_predictions")
    for r in shap_tab.rows:
        assert abs((r["base"] + r["f_0"] + r["f_1"]) - r["predicted"]) < 1e-6

    col_nodes = [n for n in res.document.nodes if getattr(n, "type", None) == "column_output"]
    assert len(col_nodes) == 1
    assert col_nodes[0].targetDatasetId == "reg-score-data"


# ---------------------------------------------------------------------------
# 4. D11 `_end` Encoded Dataset + Unicode/Spaces + Integer Nominal Factor Hygiene
# ---------------------------------------------------------------------------


def test_d11_encoded_classification_and_prediction_no_leaks(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    n = 90
    n0, n1 = 45, 45
    # Column names with spaces & Unicode + 0/1 integer nominal target
    train_df = pl.DataFrame(
        {
            "Target Class (0/1)": pl.Series(
                "Target Class (0/1)", ["0"] * n0 + ["1"] * n1, dtype=pl.Enum(["1", "0"])
            ),
            "Feature α (score)": np.concatenate(
                [rng.normal(-1.5, 0.7, n0), rng.normal(1.5, 0.7, n1)]
            ).tolist(),
            "Feature β / ratio": np.concatenate(
                [rng.normal(-1.0, 0.8, n0), rng.normal(1.2, 0.8, n1)]
            ).tolist(),
        }
    )

    ds, d2t = make_encoded_dataset(train_df, tmp_path / "train_v3", dataset_id="enc-train")
    t_col = d2t["Target Class (0/1)"]
    f1_col = d2t["Feature α (score)"]
    f2_col = d2t["Feature β / ratio"]
    assert t_col.startswith("jasp_enc_hex_") and t_col.endswith("_end")

    # Run LDA & Logistic & Naive Bayes on encoded dataset
    for fn, extra in [
        (
            ml_classification_lda,
            {
                "coefficientsTable": True,
                "priorTable": True,
                "meanTable": True,
                "manovaTable": True,
                "boxTest": True,
                "multicolTable": True,
                "multinormalTable": True,
                "matrixPlot": True,
            },
        ),
        (
            ml_classification_logistic_multinomial,
            {"coefTable": True, "coefTableConfInt": True, "formula": True, "saveModel": True},
        ),
        (
            ml_classification_naive_bayes,
            {"tablePosterior": True},
        ),
    ]:
        res = jt.run(
            fn,
            ds,
            {
                "target": t_col,
                "predictors": [f1_col, f2_col],
                "confusionTable": True,
                "classProportionsTable": True,
                "validationMeasures": True,
                "rocCurve": True,
                "decisionBoundary": True,
                "tableShap": True,
                "fromIndex": 1,
                "toIndex": 3,
                "setSeed": True,
                "seed": 42,
                **extra,
            },
            tmp_path=tmp_path / f"run_{fn.__name__}",
        )
        assert_valid_document(res.document)
        assert_no_leaked_tokens(res.document, check_ids=True)
        _assert_no_nan_inf_in_json(res.document)
        # Verify exact non-alphabetical factor order ["1", "0"] preserved
        conf = res.table("confusion_matrix")
        assert [r["level"] for r in conf.rows] == ["1", "0"]

        if fn is ml_classification_logistic_multinomial:
            saved_model_df = res.output_dataset("trained_model")

    # Score new D11-encoded dataset with saved model in mlPrediction!
    new_df = pl.DataFrame(
        {
            "Feature α (score)": [-1.8, 1.7, 0.1],
            "Feature β / ratio": [-1.2, 1.4, -0.3],
        }
    )
    new_ds, new_d2t = make_encoded_dataset(new_df, tmp_path / "new_v3", dataset_id="enc-new")
    model_ds = make_dataset(saved_model_df, tmp_path / "model.arrow", dataset_id="enc-model")

    pred_res = jt.run(
        ml_prediction,
        {"data": new_ds, "model": model_ds},
        {
            "predictors": [new_d2t["Feature α (score)"], new_d2t["Feature β / ratio"]],
            "predictionsTable": True,
            "predictionsTableFeatures": True,
            "tableShap": True,
            "addPredictions": True,
            "predictionsColumn": "Pred Class",
            "addProbabilities": True,
        },
        tmp_path=tmp_path / "enc_pred",
    )
    assert_valid_document(pred_res.document)
    assert_no_leaked_tokens(pred_res.document, check_ids=True)
    assert len(pred_res.table("predictions_table").rows) == 3


# ---------------------------------------------------------------------------
# 5. Step Caching (`LocalDiskCas`, `cas_threshold_ms=0`)
# ---------------------------------------------------------------------------


def test_step_caching_warm_hit_on_output_toggle(tmp_path: Path) -> None:
    df = _make_multiclass_df(n=90)
    cas = LocalDiskCas(tmp_path / "cas")
    ds = make_dataset(df, tmp_path / "data.arrow")

    base_opts = {
        "target": "species",
        "predictors": ["x1", "x2", "x3"],
        "modelOptimization": "manual",
        "noOfTrees": 25,
        "setSeed": True,
        "seed": 42,
    }

    r1 = jt.run(
        ml_classification_random_forest,
        ds,
        {**base_opts, "rocCurve": False, "confusionTable": False},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r1.stats.misses_persisted >= 1

    # Toggle rocCurve & confusionTable without changing model parameters -> warm cache hit!
    r2 = jt.run(
        ml_classification_random_forest,
        ds,
        {**base_opts, "rocCurve": True, "confusionTable": True},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r2.stats.hits >= 1
    assert r2.stats.misses_persisted == 0
    assert r2.plot("roc_curve") is not None
    assert r2.table("confusion_matrix") is not None


def test_ml_prediction_step_caching_warm_hit(tmp_path: Path) -> None:
    train_df = _make_binary_df(n=60)
    tr = jt.run(
        ml_classification_lda,
        train_df,
        {"target": "y", "predictors": ["x1", "x2"], "saveModel": True, "setSeed": True, "seed": 1},
        tmp_path=tmp_path / "tr",
    )
    model_ds = make_dataset(tr.output_dataset("trained_model"), tmp_path / "model.arrow", dataset_id="m")
    new_ds = make_dataset(
        pl.DataFrame({"x1": [-1.2, 1.5, 0.2], "x2": [-0.8, 1.1, 0.0]}),
        tmp_path / "new.arrow",
        dataset_id="d",
    )
    cas = LocalDiskCas(tmp_path / "cas")

    r1 = jt.run(
        ml_prediction,
        {"data": new_ds, "model": model_ds},
        {"predictors": ["x1", "x2"], "predictionsTable": True, "predictionsTableFeatures": False},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r1.stats.misses_persisted >= 1

    r2 = jt.run(
        ml_prediction,
        {"data": new_ds, "model": model_ds},
        {"predictors": ["x1", "x2"], "predictionsTable": True, "predictionsTableFeatures": True},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r2.stats.hits >= 1
    assert r2.stats.misses_persisted == 0
    assert "f_0" in r2.table("predictions_table").rows[0]


# ---------------------------------------------------------------------------
# 6. Empty / Unready Inputs & Edge Cases (all 10 analyses)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,fn,_", ALL_9_CLASSIFIERS)
def test_empty_and_incomplete_inputs_never_crash(name: str, fn: Any, _: dict[str, Any]) -> None:
    df = _make_binary_df(n=20)
    # No target / no predictors
    r_empty = jt.run(fn, df, {"target": "", "predictors": []})
    assert_valid_document(r_empty.document)
    assert r_empty.table("model_summary") is not None

    # Target only, no predictors
    r_no_pred = jt.run(fn, df, {"target": "y", "predictors": []})
    assert_valid_document(r_no_pred.document)

    # Too few observations -> graceful callout, no exception
    tiny = _make_binary_df(n=4)
    r_tiny = jt.run(fn, tiny, {"target": "y", "predictors": ["x1", "x2"]})
    assert_valid_document(r_tiny.document)


def test_ml_prediction_missing_swapped_and_incomplete_slots(tmp_path: Path) -> None:
    new_df = pl.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0]})

    # 1. Missing model slot
    r_no_model = jt.run(ml_prediction, {"data": new_df}, {"predictors": ["x1", "x2"]})
    assert_valid_document(r_no_model.document)
    assert any(n.id == "missing_model" for n in r_no_model.document.nodes)

    # 2. Non-model dataset bound to model slot
    r_bad_model = jt.run(
        ml_prediction, {"data": new_df, "model": new_df}, {"predictors": ["x1", "x2"]}
    )
    assert_valid_document(r_bad_model.document)
    assert any(n.id == "missing_model" for n in r_bad_model.document.nodes)

    # Create valid saved model for swapped / missing-feature tests
    train_df = _make_binary_df(n=60)
    tr = jt.run(
        ml_classification_lda,
        train_df,
        {"target": "y", "predictors": ["x1", "x2"], "saveModel": True, "setSeed": True, "seed": 1},
        tmp_path=tmp_path / "tr",
    )
    model_df = tr.output_dataset("trained_model")

    # 3. Swapped slots: trained model in "data" slot
    r_swapped = jt.run(ml_prediction, {"data": model_df, "model": new_df}, {})
    assert_valid_document(r_swapped.document)
    assert any(n.id == "missing_model" for n in r_swapped.document.nodes)
    assert r_swapped.table("model_summary") is not None

    # 4. Valid model, no predictors selected yet -> Loaded Model summary with missing-features note
    r_missing_feats = jt.run(ml_prediction, {"data": new_df, "model": model_df}, {"predictors": ["x1"]})
    assert_valid_document(r_missing_feats.document)
    summary = r_missing_feats.table("model_summary")
    assert summary.rows[0]["n_new"] is None
    assert any("missing" in fn.text.lower() and "x2" in fn.text for fn in summary.footnotes)


# ---------------------------------------------------------------------------
# 6b. Plot Quality Regressions (Decision Boundary Matrix & LDA Diagonal KDE)
# ---------------------------------------------------------------------------


def _make_four_feature_multiclass_df(seed: int = 2026) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n_per = 30
    levels = ["Zebra", "Alpha", "Middle"]
    centers = [
        (-2.6, -2.0, 1.8, -2.0),
        (0.0, 2.8, -2.2, 2.2),
        (2.8, -1.6, 2.0, 1.6),
    ]
    X = np.vstack([rng.normal(loc=c, scale=0.65, size=(n_per, 4)) for c in centers])
    y = [levels[0]] * n_per + [levels[1]] * n_per + [levels[2]] * n_per
    perm = rng.permutation(3 * n_per)
    X = X[perm]
    y = [y[int(i)] for i in perm]
    return pl.DataFrame(
        {
            "cls3": pl.Series("cls3", y, dtype=pl.Enum(levels)),
            "f1": X[:, 0].tolist(),
            "f2": X[:, 1].tolist(),
            "f3": X[:, 2].tolist(),
            "f4": X[:, 3].tolist(),
        }
    )


def test_boosting_decision_boundary_matrix_six_panels_standardized() -> None:
    df = _make_four_feature_multiclass_df()
    res = jt.run(
        ml_classification_boosting,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "noOfTrees": 20,
            "shrinkage": 0.1,
            "interactionDepth": 2,
            "minObservationsInNode": 5,
            "baggingFraction": 0.6,
            "setSeed": True,
            "seed": 42,
            "decisionBoundary": True,
        },
    )
    assert_valid_document(res.document)
    spec = res.plot("decision_boundary").spec
    assert "vconcat" in spec
    rows = spec["vconcat"]
    assert len(rows) == 3

    # Lower-triangular rows contain 1, 2, and 3 pairwise panels (total 6)
    panels: list[dict[str, Any]] = []
    expected_counts = [1, 2, 3]
    for row_spec, exp_n in zip(rows, expected_counts):
        if "hconcat" in row_spec:
            assert len(row_spec["hconcat"]) == exp_n
            panels.extend(row_spec["hconcat"])
        else:
            assert exp_n == 1
            panels.append(row_spec)
    assert len(panels) == 6

    expected_pairs = [
        ("f1", "f2"),
        ("f1", "f3"),
        ("f2", "f3"),
        ("f1", "f4"),
        ("f2", "f4"),
        ("f3", "f4"),
    ]
    actual_pairs = []
    for panel in panels:
        assert "layer" in panel and len(panel["layer"]) == 2
        bg_layer, pt_layer = panel["layer"]
        assert bg_layer["mark"]["type"] == "rect"
        assert pt_layer["mark"]["type"] == "circle"
        x_enc = bg_layer["encoding"]["x"]
        y_enc = bg_layer["encoding"]["y"]
        actual_pairs.append((x_enc["title"], y_enc["title"]))
        # Standardized features must live near [-2, 2], NOT unscaled [-4, 4]
        x_dom = x_enc["scale"]["domain"]
        y_dom = y_enc["scale"]["domain"]
        assert x_dom[0] >= -3.0 and x_dom[1] <= 3.0
        assert y_dom[0] >= -3.0 and y_dom[1] <= 3.0
        assert bg_layer["encoding"]["color"]["scale"]["domain"] == ["Zebra", "Alpha", "Middle"]
    assert actual_pairs == expected_pairs

    # Two-feature boundary remains a clean single layered panel
    res_2d = jt.run(
        ml_classification_boosting,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2"],
            "scaleVariables": True,
            "modelOptimization": "manual",
            "noOfTrees": 15,
            "setSeed": True,
            "seed": 42,
            "decisionBoundary": True,
        },
    )
    assert_valid_document(res_2d.document)
    spec_2d = res_2d.plot("decision_boundary").spec
    assert "layer" in spec_2d and "vconcat" not in spec_2d


def test_lda_matrix_diagonal_densities_unstacked_sorted_per_class() -> None:
    df = _make_four_feature_multiclass_df()
    res = jt.run(
        ml_classification_lda,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "estimationMethod": "moment",
            "setSeed": True,
            "seed": 42,
            "matrixPlot": True,
            "plotDensities": True,
            "plotStatistics": True,
        },
    )
    assert_valid_document(res.document)
    spec = res.plot("lda_matrix").spec
    assert "vconcat" in spec and len(spec["vconcat"]) == 2
    datasets = spec.get("datasets", {})

    for diag_idx in (0, 1):
        panel = spec["vconcat"][diag_idx]["hconcat"][diag_idx]
        assert "layer" in panel and len(panel["layer"]) == 2
        area_layer, line_layer = panel["layer"]
        assert area_layer["mark"]["type"] == "area"
        assert line_layer["mark"]["type"] == "line"
        # Critical: area mark must disable stacking (stack=None -> JSON null)
        # and must not carry a shared cross-class `order` channel.
        assert "stack" in area_layer["encoding"]["y"]
        assert area_layer["encoding"]["y"]["stack"] is None
        assert "order" not in area_layer["encoding"]
        assert "order" not in line_layer["encoding"]
        assert area_layer["encoding"]["color"]["scale"]["domain"] == ["Zebra", "Alpha", "Middle"]

        data_ref = panel["data"]["name"]
        rows = datasets[data_ref]
        by_class: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_class.setdefault(row["Class"], []).append(row)
        assert set(by_class.keys()) == {"Zebra", "Alpha", "Middle"}
        for cls_name, cls_rows in by_class.items():
            xs = [r["x"] for r in cls_rows]
            ds = [r["d"] for r in cls_rows]
            assert len(xs) >= 50
            assert all(xs[k] < xs[k + 1] for k in range(len(xs) - 1)), f"{cls_name} x not strictly sorted"
            assert all(np.isfinite(d) and d >= 0.0 for d in ds)
            assert max(ds) > 0.1


# ---------------------------------------------------------------------------
# 7. QML Options Coverage Check (0 warnings across all 10 analyses)
# ---------------------------------------------------------------------------


def test_qml_options_zero_warnings_for_all_10_analyses() -> None:
    qml_dir = MODULE.ui_dir / "qml"
    assert qml_dir.is_dir()

    target_analyses = [
        "mlClassificationBoosting",
        "mlClassificationDecisionTree",
        "mlClassificationKnn",
        "mlClassificationLda",
        "mlClassificationLogisticMultinomial",
        "mlClassificationNaiveBayes",
        "mlClassificationNeuralNetwork",
        "mlClassificationRandomForest",
        "mlClassificationSvm",
        "mlPrediction",
    ]

    # Same regex pattern used by jasp-check --check-qml-options for direct QML control names
    name_re = re.compile(r'name\s*:\s*"([^"]+)"')
    for analysis_name in target_analyses:
        fn = MODULE.analyses[analysis_name]
        spec = fn.__jasp_analysis__
        opts_cls = spec.options_model
        assert opts_cls is not None
        known_names: set[str] = set()
        for fname, field_info in opts_cls.model_fields.items():
            known_names.add(fname)
            if field_info.alias:
                known_names.add(field_info.alias)

        qml_path = qml_dir / f"{analysis_name}.qml"
        assert qml_path.is_file(), f"Missing QML file: {qml_path}"
        found = set(name_re.findall(qml_path.read_text())) - {"variables"}
        missing = sorted(found - known_names)
        assert not missing, f"{analysis_name}.qml controls missing from OptionsModel: {missing}"


# ---------------------------------------------------------------------------
# 8. Wave 4 P1 Plot Parity Regression Tests
# ---------------------------------------------------------------------------


def test_wave4_p1_ml_plot_parity_fixes() -> None:
    from jasp_machine_learning._plots import (
        plot_bar_importance,
        plot_boosting_oob,
        plot_line_curve,
    )

    df = _make_four_feature_multiclass_df()

    # 1. Boosting OOB: 2x multinomial deviance scale + LOESS smooth + y=0 rule + integer x
    r_boost = jt.run(
        ml_classification_boosting,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "noOfTrees": 20,
            "shrinkage": 0.1,
            "interactionDepth": 2,
            "minObservationsInNode": 5,
            "baggingFraction": 0.6,
            "setSeed": True,
            "seed": 42,
            "outOfBagImprovementPlot": True,
        },
    )
    assert_valid_document(r_boost.document)
    oob_spec = r_boost.plot("oob_improvement").spec
    assert "layer" in oob_spec
    oob_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in oob_spec["layer"]]
    assert "rule" in oob_marks and "line" in oob_marks
    line_ly = next(ly for ly in oob_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line")
    assert line_ly["encoding"]["color"]["sort"] == ["Training OOB", "Smoothed trend"]
    assert line_ly["encoding"]["x"]["axis"]["tickMinStep"] == 1
    oob_rows = oob_spec["datasets"][line_ly["data"]["name"]]
    train_oob_ys = [row["y"] for row in oob_rows if row["Series"] == "Training OOB"]
    assert max(train_oob_ys) > 0.25  # 2x multinomial deviance scale (was ~0.18 before fix)

    # 2. Decision Tree: boxed rounded rect nodes + clipped edges + centered multiline text
    r_dt = jt.run(
        ml_classification_decision_tree,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "complexityParameter": 0.01,
            "setSeed": True,
            "seed": 42,
            "decisionTreePlot": True,
        },
    )
    assert_valid_document(r_dt.document)
    dt_spec = r_dt.plot("decision_tree_plot").spec
    dt_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in dt_spec["layer"]]
    assert dt_marks == ["rule", "rect", "text", "text", "text"]
    rect_ly = dt_spec["layer"][1]
    assert rect_ly["mark"]["cornerRadius"] == 6
    assert rect_ly["encoding"]["fill"]["legend"]["title"] == "Node"
    assert rect_ly["encoding"]["stroke"]["legend"]["title"] == "Node"
    text_ly = dt_spec["layer"][2]
    assert text_ly["mark"]["baseline"] == "middle" and text_ly["mark"]["lineBreak"] == "\n"
    yes_rows = dt_spec["datasets"][dt_spec["layer"][3]["data"]["name"]]
    no_rows = dt_spec["datasets"][dt_spec["layer"][4]["data"]["name"]]
    assert all(r["branch"] == "Yes" for r in yes_rows)
    assert all(r["branch"] == "No" for r in no_rows)

    # 3. Neural Network: clipped edges + non-overlapping left/right/centered labels
    r_nn = jt.run(
        ml_classification_neural_network,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "layers": [{"nodes": 3}],
            "setSeed": True,
            "seed": 42,
            "networkGraph": True,
        },
    )
    assert_valid_document(r_nn.document)
    nn_spec = r_nn.plot("network_graph").spec
    nn_text_aligns = [
        ly["mark"].get("align")
        for ly in nn_spec["layer"]
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "text"
    ]
    assert {"center", "right", "left"}.issubset(set(nn_text_aligns))

    # 4. KNN & Elbow integer x ticks, domain padding, and flat-y guard
    flat_spec = plot_line_curve(
        {"Validation set": ([1, 2, 3, 4, 5, 6], [1.0] * 6), "Training set": ([1, 2, 3, 4, 5, 6], [1.0] * 6)},
        x_title="Number of Nearest Neighbors",
        y_title="Classification Accuracy",
        optimal_x=1.0,
        optimal_y=1.0,
        highlight_optimal_point=True,
        integer_x=True,
        show_points=True,
    ).to_dict()
    f_line = flat_spec["layer"][0]
    assert f_line["encoding"]["x"]["axis"]["values"] == [1, 2, 3, 4, 5, 6]
    assert f_line["encoding"]["x"]["scale"]["domain"][0] < 1.0
    assert f_line["encoding"]["x"]["scale"]["domain"][1] > 6.0
    y_dom = f_line["encoding"]["y"]["scale"]["domain"]
    assert y_dom[1] - y_dom[0] >= 0.3  # expanded away from single-tick 1.0

    # 5. Random Forest: Breiman OOB MDA non-degenerate & importance bar ticks spaced (tickCount=6, nice=6, no 'Feature' y-title)
    r_rf = jt.run(
        ml_classification_random_forest,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "noOfTrees": 20,
            "baggingFraction": 0.6,
            "noOfPredictors": "auto",
            "setSeed": True,
            "seed": 42,
            "accuracyDecreasePlot": True,
            "purityIncreasePlot": True,
        },
    )
    assert_valid_document(r_rf.document)
    acc_spec = r_rf.plot("accuracy_decrease").spec
    assert acc_spec["encoding"]["x"]["axis"]["tickCount"] == 6
    assert acc_spec["encoding"]["x"]["scale"]["nice"] == 6
    assert acc_spec["encoding"]["y"]["title"] is None
    acc_rows = acc_spec["datasets"][acc_spec["data"]["name"]]
    assert sum(1 for row in acc_rows if row["Value"] > 0.01) >= 3

    # 6. Boosting deviance (1x multinomial log-loss + y=0 rule), relative influence labels, & decision boundary stroke
    r_b_all = jt.run(
        ml_classification_boosting,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "noOfTrees": 20,
            "shrinkage": 0.1,
            "interactionDepth": 2,
            "minObservationsInNode": 5,
            "baggingFraction": 0.6,
            "setSeed": True,
            "seed": 42,
            "deviancePlot": True,
            "relativeInfluencePlot": True,
            "decisionBoundary": True,
        },
    )
    assert_valid_document(r_b_all.document)
    dev_spec = r_b_all.plot("deviance").spec
    dev_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in dev_spec["layer"]]
    assert "rule" in dev_marks and "line" in dev_marks
    dev_line = next(ly for ly in dev_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line")
    dev_ys = [row["y"] for row in dev_spec["datasets"][dev_line["data"]["name"]]]
    assert max(dev_ys) < 1.3  # 1x multinomial deviance (~ln(3) = 1.10), not doubled (~1.83)

    ri_spec = r_b_all.plot("relative_influence").spec
    assert ri_spec["encoding"]["x"]["title"] == "Relative Influence"
    assert ri_spec["encoding"]["x"]["scale"]["nice"] == 6
    assert ri_spec["encoding"]["y"]["title"] is None

    db_spec = r_b_all.plot("decision_boundary").spec
    first_panel = db_spec["vconcat"][0]
    rect_ly = first_panel["layer"][0]
    assert rect_ly["mark"]["type"] == "rect"
    assert rect_ly["mark"]["strokeWidth"] == 0.5
    assert rect_ly["encoding"]["stroke"]["field"] == "Class"

    # Also verify standalone helper exports
    assert "layer" in plot_boosting_oob([1, 2, 3, 4, 5, 6], [0.4, 0.3, 0.2, 0.1, 0.05, 0.02], y_title="OOB").to_dict()
    bar_spec = plot_bar_importance(["a", "b"], [0.44, 0.2], x_title="Score").to_dict()
    assert bar_spec["encoding"]["x"]["axis"]["tickCount"] == 6
    assert bar_spec["encoding"]["x"]["scale"]["nice"] == 6
    assert bar_spec["encoding"]["y"]["title"] is None


def test_wave6_andrews_curves_parity_and_dark_legibility() -> None:
    """Wave 6 P0: Andrews curves match Classic/R NG cosine-first basis, stratified full-data count, and Dark legibility."""
    rng = np.random.default_rng(20261231)
    n_per = 30
    lvls = ["Zebra", "Alpha", "Middle"]
    centers = [(-2.6, -2.0, 1.8, -2.0), (0.0, 2.8, -2.2, 2.2), (2.8, -1.6, 2.0, 1.6)]
    X = np.vstack([rng.normal(loc=c, scale=0.65, size=(n_per, 4)) for c in centers])
    y = [lvls[0]] * n_per + [lvls[1]] * n_per + [lvls[2]] * n_per
    df = pl.DataFrame(
        {
            "cls3": pl.Series("cls3", y, dtype=pl.Enum(lvls)),
            "f1": X[:, 0].tolist(),
            "f2": X[:, 1].tolist(),
            "f3": X[:, 2].tolist(),
            "f4": X[:, 3].tolist(),
        }
    )

    res = jt.run(
        ml_classification_boosting,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "noOfTrees": 20,
            "shrinkage": 0.1,
            "interactionDepth": 2,
            "minObservationsInNode": 5,
            "baggingFraction": 0.6,
            "setSeed": True,
            "seed": 42,
            "andrewsCurve": True,
        },
    )
    assert_valid_document(res.document)
    spec = res.plot("andrews_curve").spec
    rows = spec["datasets"][spec["data"]["name"]]
    obs_ids = {r["ObsId"] for r in rows}
    # Stratified 60 curves across full dataset (not 18 test-only curves), kept <= 2,950 inline rows
    assert len(obs_ids) == 60
    assert len(rows) <= 2950
    assert spec["mark"]["opacity"] >= 0.5
    assert spec["mark"]["strokeWidth"] >= 1.2
    assert spec["encoding"]["color"]["legend"]["symbolOpacity"] == 1.0
    assert spec["encoding"]["color"]["sort"] == lvls
    assert spec["encoding"]["color"]["scale"]["domain"] == lvls

    # Verify Classic / R NG cosine-first basis: f(t) = x1 + x2*cos(t) + x3*sin(t) + x4*cos(2t)
    # At t = 0: Zebra strongly negative (~ -3.2), Alpha strongly positive (~ +2.2)
    z_at_0 = [r["f_t"] for r in rows if r["Class"] == "Zebra" and abs(r["t"]) < 1e-6]
    a_at_0 = [r["f_t"] for r in rows if r["Class"] == "Alpha" and abs(r["t"]) < 1e-6]
    assert np.mean(z_at_0) < -2.0
    assert np.mean(a_at_0) > 1.5


def test_wave9_rf_oob_accuracy_masks_inbag_rows_and_zero_oob_edge_case() -> None:
    """Wave 9 P0: RF OOB classification accuracy masks never-OOB NaN rows and handles 0-OOB cleanly."""
    from types import SimpleNamespace
    from jasp_machine_learning.classification import _rf_oob_accuracy

    # 1. Edge cases: 0 rows OOB (all NaN or all-zero rows as in sklearn >= 1.5) must return NaN
    y_ten = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    fake_zero_nan = SimpleNamespace(
        classes_=np.array([0, 1, 2]),
        oob_decision_function_=np.full((10, 3), np.nan),
        oob_score_=0.3,
    )
    fake_zero_zeros = SimpleNamespace(
        classes_=np.array([0, 1, 2]),
        oob_decision_function_=np.zeros((10, 3), dtype=np.float64),
        oob_score_=0.3,
    )
    assert np.isnan(_rf_oob_accuracy(fake_zero_nan, y_ten))
    assert np.isnan(_rf_oob_accuracy(fake_zero_zeros, y_ten))

    # 2. Partial OOB (e.g. tree 1): 4 OOB rows all right (1.0), 6 in-bag NaN/zero rows must be excluded
    oob_mat = np.zeros((10, 3), dtype=np.float64)
    oob_mat[0] = [1.0, 0.0, 0.0]
    oob_mat[1] = [0.0, 1.0, 0.0]
    oob_mat[2] = [0.0, 0.0, 1.0]
    oob_mat[3] = [0.0, 1.0, 0.0]
    oob_mat[4] = [np.nan, np.nan, np.nan]
    fake_partial = SimpleNamespace(
        classes_=np.array([0, 1, 2]),
        oob_decision_function_=oob_mat,
        oob_score_=0.4,
    )
    y_true = np.array([0, 1, 2, 1, 1, 2, 1, 2, 1, 2])
    assert _rf_oob_accuracy(fake_partial, y_true) == pytest.approx(1.0)

    # 3. End-to-end 3-class RF manual 20 trees: tree-1 OOB accuracy must not plunge to ~0.68
    rng = np.random.default_rng(20261231)
    n_per = 30
    lvls = ["Zebra", "Alpha", "Middle"]
    centers = [(-2.6, -2.0, 1.8, -2.0), (0.0, 2.8, -2.2, 2.2), (2.8, -1.6, 2.0, 1.6)]
    X = np.vstack([rng.normal(loc=c, scale=0.65, size=(n_per, 4)) for c in centers])
    y = [lvls[0]] * n_per + [lvls[1]] * n_per + [lvls[2]] * n_per
    df = pl.DataFrame(
        {
            "cls3": pl.Series("cls3", y, dtype=pl.Enum(lvls)),
            "f1": X[:, 0].tolist(),
            "f2": X[:, 1].tolist(),
            "f3": X[:, 2].tolist(),
            "f4": X[:, 3].tolist(),
        }
    )
    res = jt.run(
        ml_classification_random_forest,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3", "f4"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "noOfTrees": 20,
            "baggingFraction": 0.6,
            "noOfPredictors": "auto",
            "setSeed": True,
            "seed": 42,
            "treesVsModelErrorPlot": True,
        },
    )
    assert_valid_document(res.document)
    spec = res.plot("oob_accuracy").spec
    ds_name = spec["data"]["name"] if "data" in spec else spec["layer"][0]["data"]["name"]
    rows = spec["datasets"][ds_name]
    tree1 = [r["y"] for r in rows if r["x"] == 1.0]
    assert len(tree1) == 1
    assert tree1[0] >= 0.90, f"Expected masked tree-1 OOB accuracy >= 0.90, got {tree1[0]}"


def test_wave9_neural_network_plot_renders_bias_nodes_and_edges() -> None:
    """Wave 9 P1: Network Structure Plot renders labeled Bias nodes and weighted bias edges."""
    rng = np.random.default_rng(7)
    n_per = 25
    lvls = ["Zebra", "Alpha", "Middle"]
    centers = [(-2.5, -2.0, 1.5), (0.0, 2.5, -2.0), (2.5, -1.5, 2.0)]
    X = np.vstack([rng.normal(loc=c, scale=0.6, size=(n_per, 3)) for c in centers])
    y = [lvls[0]] * n_per + [lvls[1]] * n_per + [lvls[2]] * n_per
    df = pl.DataFrame(
        {
            "cls3": pl.Series("cls3", y, dtype=pl.Enum(lvls)),
            "f1": X[:, 0].tolist(),
            "f2": X[:, 1].tolist(),
            "f3": X[:, 2].tolist(),
        }
    )
    res = jt.run(
        ml_classification_neural_network,
        df,
        {
            "target": "cls3",
            "predictors": ["f1", "f2", "f3"],
            "scaleVariables": True,
            "holdoutData": "holdoutManual",
            "testDataManual": 0.2,
            "modelOptimization": "manual",
            "layers": [{"nodes": 3}],
            "actfct": "sigmoid",
            "setSeed": True,
            "seed": 42,
            "networkGraph": True,
        },
    )
    assert_valid_document(res.document)
    spec = res.plot("network_graph").spec
    all_rows = [row for ds in spec.get("datasets", {}).values() for row in ds]
    bias_positions = {
        (r["x"], r["y"])
        for r in all_rows
        if r.get("Layer") == "Bias" and r.get("label") == "Bias"
    }
    bias_edges = [r for r in all_rows if r.get("From") == "Bias"]
    assert len(bias_positions) == 2  # Input->Hidden and Hidden->Output bias nodes
    assert len(bias_edges) == 6  # 3 hidden + 3 output bias edges
    # Layer legend must include Bias
    fill_domains = [
        ly.get("encoding", {}).get("fill", {}).get("scale", {}).get("domain")
        for ly in spec.get("layer", [])
        if "fill" in ly.get("encoding", {})
    ]
    assert any(d and "Bias" in d for d in fill_domains)
