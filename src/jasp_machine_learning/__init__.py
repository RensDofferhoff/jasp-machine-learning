"""NEO JASP Machine Learning module (`jaspMachineLearningNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from .classification import (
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
from .clustering import (
    ml_clustering_density_based,
    ml_clustering_fuzzy_c_means,
    ml_clustering_hierarchical,
    ml_clustering_kmeans,
    ml_clustering_model_based,
    ml_clustering_random_forest,
)
from .prediction import ml_prediction
from .regression import (
    ml_regression_boosting,
    ml_regression_decision_tree,
    ml_regression_knn,
    ml_regression_linear,
    ml_regression_neural_network,
    ml_regression_random_forest,
    ml_regression_regularized,
    ml_regression_svm,
)

_UI_DIR = Path(str(files("jasp_machine_learning") / "jaspMachineLearningNeo"))

MODULE = jasp.JaspModule(
    name="jaspMachineLearningNeo",
    version="0.1.0",
    analyses={
        # Supervised Regression (8)
        "mlRegressionBoosting": ml_regression_boosting,
        "mlRegressionDecisionTree": ml_regression_decision_tree,
        "mlRegressionKnn": ml_regression_knn,
        "mlRegressionLinear": ml_regression_linear,
        "mlRegressionNeuralNetwork": ml_regression_neural_network,
        "mlRegressionRandomForest": ml_regression_random_forest,
        "mlRegressionRegularized": ml_regression_regularized,
        "mlRegressionSvm": ml_regression_svm,
        # Supervised Classification (9)
        "mlClassificationBoosting": ml_classification_boosting,
        "mlClassificationDecisionTree": ml_classification_decision_tree,
        "mlClassificationKnn": ml_classification_knn,
        "mlClassificationLda": ml_classification_lda,
        "mlClassificationLogisticMultinomial": ml_classification_logistic_multinomial,
        "mlClassificationNaiveBayes": ml_classification_naive_bayes,
        "mlClassificationNeuralNetwork": ml_classification_neural_network,
        "mlClassificationRandomForest": ml_classification_random_forest,
        "mlClassificationSvm": ml_classification_svm,
        # Multi-Dataset Prediction (1)
        "mlPrediction": ml_prediction,
        # Unsupervised Clustering (6)
        "mlClusteringDensityBased": ml_clustering_density_based,
        "mlClusteringFuzzyCMeans": ml_clustering_fuzzy_c_means,
        "mlClusteringHierarchical": ml_clustering_hierarchical,
        "mlClusteringModelBased": ml_clustering_model_based,
        "mlClusteringKMeans": ml_clustering_kmeans,
        "mlClusteringRandomForest": ml_clustering_random_forest,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = ["MODULE"]
