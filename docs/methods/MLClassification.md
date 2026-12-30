# Methods Card: Machine Learning Classification & Multi-Dataset Prediction

> **Tier 2 Analysis Specification** — Documents the exact estimators, loss functions, hyperparameter tuning loops, classification metrics, explainability algorithms, workspace model serialization (`TrainedModelArtifact`), QML option mappings, and reference comparisons for all nine classification analyses plus `mlPrediction` in `jasp-machine-learning`.

- **Analysis ID(s):** `mlClassificationBoosting`, `mlClassificationDecisionTree`, `mlClassificationKnn`, `mlClassificationLda`, `mlClassificationLogisticMultinomial`, `mlClassificationNaiveBayes`, `mlClassificationNeuralNetwork`, `mlClassificationRandomForest`, `mlClassificationSvm`, `mlPrediction`
- **Source:** `python/modules/jasp-machine-learning/src/jasp_machine_learning/classification.py`, `prediction.py`, `_common.py`, `_model_artifact.py`, `_plots.py`
- **Core Packages & Tier 1 Chapters:** `jasp_stats` (`fit_glm_irls`, `link_inv`, `link_fun`, `dmu_deta`, `mardia_test`, `safe_mean_and_std`, `safe_std`, `safe_mean`), `jasp_graphs` (`fft_gaussian_kde`), `scikit-learn` (`GradientBoostingClassifier`, `DecisionTreeClassifier`, `KNeighborsClassifier`, `LinearDiscriminantAnalysis`, `MinCovDet`, `LogisticRegression`, `MLPClassifier`, `RandomForestClassifier`, `SVC`), `scipy`, `blake3`; see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03: Linear Models, GLMs, LMMs & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspMachineLearning` + `gbm`, `rpart`, `kknn`, `MASS` (`lda`), `VGAM` (`vglm`), `stats` (`glm`), `e1071` (`naiveBayes`, `svm`), `neuralnet`, `randomForest`, `biotools` (`boxM`), `MVN`, `DALEX`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Data Splitting, Feature Encoding & Evaluation Metrics

Implemented in `prepare_supervised_data` (`_common.py`) and `fit_feature_schema` (`_model_artifact.py`). After listwise complete-case filtering, data are split into training/validation and holdout test sets (stratified when every class has $\ge 2$ rows and split sizes exceed $K$), or split via a user-provided $0/1$ `testSetIndicatorVariable`. Numeric features are standardized on the **training split only** using $z_{ij} = (x_{ij} - \bar{x}_j) / s_j$ ($\mathrm{ddof} = 1$) when `scaleVariables = True`; categorical predictors are one-hot encoded preserving `jasp.factor_levels` (`drop_first = True` for Logistic/Multinomial, `drop_first = False` otherwise).

For each class $c \in \lbrace 1, \dots, K \rbrace$ on the test set (`compute_classification_metrics`), one-vs-rest confusion counts $(\mathrm{TP}_c, \mathrm{TN}_c, \mathrm{FP}_c, \mathrm{FN}_c)$ yield:

```math
\begin{aligned}
\mathrm{Accuracy}_c &= \frac{\mathrm{TP}_c + \mathrm{TN}_c}{N}, \qquad
\mathrm{Precision}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c}, \qquad
\mathrm{Recall}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}, \qquad
F_{1, c} = \frac{2\,\mathrm{Precision}_c\,\mathrm{Recall}_c}{\mathrm{Precision}_c + \mathrm{Recall}_c} \\
\mathrm{MCC}_c &= \frac{\mathrm{TP}_c \mathrm{TN}_c - \mathrm{FP}_c \mathrm{FN}_c}{\sqrt{(\mathrm{TP}_c + \mathrm{FP}_c)(\mathrm{TP}_c + \mathrm{FN}_c)(\mathrm{TN}_c + \mathrm{FP}_c)(\mathrm{TN}_c + \mathrm{FN}_c)}}, \qquad
\mathrm{TS}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c + \mathrm{FP}_c}, \qquad
\mathrm{STP}_c = \frac{\mathrm{TP}_c + \mathrm{FP}_c}{N}
\end{aligned} \tag{1.1}
```

along with $\mathrm{FPR}_c$, $\mathrm{FDR}_c$, $\mathrm{NPV}_c$, $\mathrm{TNR}_c$, $\mathrm{FNR}_c$, $\mathrm{FOR}_c$, and one-vs-rest $\mathrm{AUC}_c$ (`sklearn.metrics.roc_auc_score`). In the `Average / Total` row, Precision, Recall, and $F_1$ are support-weighted averages, Statistical Parity (`STP`) is summed, and all remaining metrics are unweighted class means.

### 1.2 Per-Model Classification Algorithms

1. **Gradient Boosting (`mlClassificationBoosting`):** Fits `sklearn.ensemble.GradientBoostingClassifier` minimizing binomial ($K = 2$) or multinomial ($K > 2$) deviance ($2 \times \text{log loss}$) with learning rate $\eta$ (`shrinkage`), tree depth `interactionDepth`, `min_samples_leaf`, and stochastic subsampling (`baggingFraction`, clamped to $[0.1, 0.95]$). In optimized mode, `staged_predict_proba` sweeps $t = 1, \dots, T_{\max}$ on the validation set or k-fold CV splits and selects $t^{\ast} = \arg\min_t \mathrm{Deviance}_{\mathrm{val}}(t)$.
2. **Decision Tree (`mlClassificationDecisionTree`):** Fits `sklearn.tree.DecisionTreeClassifier` using Gini impurity $G(m) = 1 - \sum_{c=1}^K \hat{p}_{mc}^2$ with cost-complexity pruning objective $R_\alpha(T) = R(T) + \alpha |T|$ (`ccp_alpha`). In optimized mode, evaluates candidate $\alpha$ values from `cost_complexity_pruning_path` merged with a 31-point grid on $[0, \alpha_{\max}]$ ($\le 60$ points) and maximizes validation accuracy.
3. **K-Nearest Neighbors (`mlClassificationKnn`):** Fits `sklearn.neighbors.KNeighborsClassifier` with Minkowski metric $d_p(x, x') = \bigl(\sum_j |x_j - x'_j|^p\bigr)^{1/p}$ ($p = 1$ Manhattan or $p = 2$ Euclidean) and picklable `KnnKernelWeights` implementing all 10 `kknn` kernels: `rectangular` ($1$), `triangular` ($1 - u$), `epanechnikov` ($\frac{3}{4}(1 - u^2)$), `biweight` ($\frac{15}{16}(1 - u^2)^2$), `triweight` ($\frac{35}{32}(1 - u^2)^3$), `cos` ($\cos(\pi u / 2)$), `inv` ($1 / \max(d, 10^{-6})$), `gaussian` ($\phi(u)$), `rank` ($(k - r + 1)/k$), and Samworth `optimal` ($2(1 - (2r - 1)/(2k))$), where $u = d / (1.0001 d_{\max})$. Optimized mode selects $k \in \lbrace 1, \dots, k_{\max} \rbrace$ maximizing validation, k-fold CV, or leave-one-out CV ($n \le 200$) accuracy.
4. **Linear Discriminant Analysis (`mlClassificationLda`):** Fits `sklearn.discriminant_analysis.LinearDiscriminantAnalysis` on numeric predictors (`moment`: `solver = "svd"`; `mle`: `solver = "svd"` with $\sqrt{n / (n - K)}$ scaling adjustment matching `MASS::lda`; `covMve`: `solver = "eigen"` with `MinCovDet` robust covariance and Ledoit–Wolf fallback; `t`: approximated via Ledoit–Wolf `shrinkage = "auto"`). Assumption diagnostics compute:
   - **Wilks' $\Lambda$ & Rao's $F$ (`_compute_lda_manova`):** $\Lambda = |W| / |T|$ with Rao's approximate $F$ and per-feature one-way ANOVAs.
   - **Box's $M$ (`_compute_box_m`):** $M = \bigl(\sum \nu_c\bigr)\ln|S_p| - \sum \nu_c \ln|S_c|$ and $\chi^2 = M(1 - c_0)$ with $\mathrm{df} = \frac{1}{2}p(p + 1)(K - 1)$.
   - **Multicollinearity (`_compute_multicollinearity`):** $\mathrm{Tolerance}_j = 1 - R_j^2$ and $\mathrm{VIF}_j = 1 / \mathrm{Tolerance}_j$.
   - **Multivariate normality:** Mardia's skewness and kurtosis via `jasp_stats.mardia_test`.
5. **Logistic & Multinomial Regression (`mlClassificationLogisticMultinomial`):**
   - **Binary ($K = 2$):** Picklable `BinaryGlmClassifier` supporting five link functions (`logit`, `probit`, `cloglog`, `cauchit`, `log`). Fits exact damped IRLS via `jasp_stats.fit_glm_irls` when unseparated and well-conditioned, falling back to L2-regularized ($\lambda = 10^{-6}$) L-BFGS-B with Fisher information covariance $I(\hat{\beta}) = X^\top W X + \lambda P$.
   - **Multiclass ($K > 2$):** Fits `sklearn.linear_model.LogisticRegression(alpha = 1e-6, max_iter = 1000)` and re-parameterizes log-odds relative to the last class $K$: $\eta_{ic} = \ln(P(Y_i = c) / P(Y_i = K)) = x_i^\top (\beta_c - \beta_K)$ for $c = 1, \dots, K - 1$, with Wald standard errors from the inverted $(K - 1)q \times (K - 1)q$ block Fisher information matrix $H_{c_1 c_2} = X^\top \mathrm{diag}\bigl(p_{c_1}(\delta_{c_1 c_2} - p_{c_2})\bigr) X + 10^{-8} I$.
6. **Naive Bayes (`mlClassificationNaiveBayes`):** Picklable `MixedNaiveBayesClassifier` modeling class-conditional independence:

```math
\log P(Y = c \mid x) = \text{const} + \log \hat{\pi}_c + \sum_{j \in \mathcal{C}} \log \frac{n_{c, j, x_j} + \alpha}{n_c + \alpha L_j} + \sum_{j \in \mathcal{N}} \left[-\frac{1}{2}\log(2\pi\hat{\sigma}_{cj}^2) - \frac{(x_j - \hat{\mu}_{cj})^2}{2\hat{\sigma}_{cj}^2}\right] \tag{1.2}
```

where categorical features use Laplace smoothing $\alpha \ge 0$ (`smoothingParameter`) and numeric features use per-class Gaussian MLE/sample mean and $\mathrm{ddof} = 1$ SD (floored at $\max(0.01 s_{\mathrm{global}, j}, 10^{-3})$ when near-constant).
7. **Neural Network (`mlClassificationNeuralNetwork`):** Fits `sklearn.neural_network.MLPClassifier` (cross-entropy loss) on numeric predictors, mapping the 16 JASP activation choices onto `identity`, `logistic`, `tanh`, or `relu` (`_map_sklearn_activation`, while the activation plot displays the exact analytical curve of all 16 functions). Uses `sgd` for `backprop`, `lbfgs` for $n \le 400$, and `adam` for $n > 400$. Optimized mode runs a genetic topology search (population $\le 10$, generations $\le 5$, layers $\le 3$, nodes/layer $\le 10$, elitism, uniform crossover, random mutation) maximizing validation accuracy (tie-breaking on fewer total nodes).
8. **Random Forest (`mlClassificationRandomForest`):** Fits `sklearn.ensemble.RandomForestClassifier` (Gini impurity, `bootstrap = True`, `oob_score = True`, `max_samples = baggingFraction`, `max_features` $= \lfloor\sqrt{p_{\mathrm{enc}}}\rfloor$ or manual). Traces OOB and validation accuracy via `warm_start = True` over up to 25 tree checkpoints, choosing `best_trees` maximizing validation (or OOB) accuracy. Feature plots report grouped Gini impurity decrease (`feature_importances_`) and 8-permutation accuracy decrease on the validation (or training) set.
9. **Support Vector Machine (`mlClassificationSvm`):** Fits `sklearn.svm.SVC` with soft-margin violation cost $C$ (`cost`) and four kernels: `linear` ($x^\top x'$), `radial` ($\exp(-\gamma \lVert x - x' \rVert_2^2)$), `polynomial` ($(\gamma x^\top x' + c_0)^d$), and `sigmoid` ($\tanh(\gamma x^\top x' + c_0)$), enabling Platt scaling (`probability = True`) with logistic/softmax `decision_function` fallback. Optimized mode sweeps a 25-point linear grid $C \in [0.05, C_{\max}]$ maximizing validation accuracy.

### 1.3 Explainability & `TrainedModelArtifact` Serialization (`mlPrediction`)

- **Permutation Importance (`compute_permutation_importance`):** Shuffles each raw predictor $B$ times (default $50$, max $200$) on the test set and computes mean dropout loss: $1 - \mathrm{AUC}$ for binary ($K = 2$) and multi-class cross-entropy (`log_loss`) for $K > 2$.
- **Additive Explanations (`compute_additive_explanations`):** Exact break-down sequential conditioning over up to 100 background training rows (ordered by single-feature marginal impact on the predicted class probability), guaranteeing $\mathrm{Base} + \sum_j \phi_j = \hat{p}_{\hat{c}}(x)$.
- **Workspace Model Artifact (`_model_artifact.py`, `mlPrediction`):** `serialize_model_to_dataframe` packages a `TrainedModelArtifact` (`task`, `method`, `target_name`, `class_levels`, `n_train`, `scaled`, `hyperparameters`, `feature_schema`, pickled `estimator`, and up to 100 sampled `background_rows`) using `zlib` level-6 compression, base64 encoding, and a `blake3` integrity checksum inside a 1-row Polars dataset (`jasp-ml-model-v1`) emitted via `report.output_dataset`. `mlPrediction` accepts `datasets = {"data": ..., "model": ...}`, verifies format and checksum, matches features by decoded display name, transforms new rows with the saved `feature_schema`, caches predictions via `_step_score_new_data`, and writes predicted classes/probabilities back to `target = "data"`.

---

## 2. QML Option Mapping & Defaults

### Shared Supervised Classification & Prediction Options

| Analysis(es) | UI / QML Option | Python Field | Default | Role |
|---|---|---|---|---|
| All 9 classifiers | `target`, `predictors`, `scaleVariables`, `setSeed`, `seed` | `target`, `predictors`, `scale_variables`, `set_seed`, `seed` | `""`, `[]`, `True`, `False`, `1` *(effective default `42`)* | Target factor ($\ge 2$ levels), features, training-only Z-scoring, deterministic RNG seed. |
| All 9 classifiers | `holdoutData`, `testDataManual`, `testSetIndicatorVariable`, `modelValid`, `validationDataManual`, `noOfFolds` | `holdout_data`, `test_data_manual`, `test_set_indicator_variable`, `model_valid`, `validation_data_manual`, `no_of_folds` | `"holdoutManual"`, `20%`, `""`, `"validationManual"`, `20%`, `5` | Holdout test split and validation/CV protocol for tuned models. |
| All 9 classifiers | `confusionTable*`, `classProportionsTable`, `validationMeasures`, `featureImportanceTable*`, `tableShap*`, `rocCurve`, `andrewsCurve`, `decisionBoundary*`, `dataSplitPlot` | `confusion_*`, `class_proportions_table`, `validation_measures`, `feature_importance_*`, `table_shap`, `from_index`, `to_index`, `roc_curve`, `andrews_curve`, `decision_boundary*`, `data_split_plot` | Tables/plots `False`; permutations `50`; explain rows `1..5`; boundary points/legend `True` | Shared evaluation tables, explainability tables, and Vega-Lite diagnostic plots. |
| All 9 + `mlPrediction` | `addPredictions`, `predictionsColumn`, `addProbabilities`, `addIndicator`, `testIndicatorColumn`, `saveModel`, `saveModelTitle` | `add_predictions`, `predictions_column`, `add_probabilities`, `add_indicator`, `test_indicator_column`, `save_model`, `save_model_title` | All `False` / `""` | Emits predicted class/probability columns, test indicator column, and workspace `TrainedModelArtifact` dataset. |

### Per-Model Hyperparameter & Diagnostic Options

| Analysis ID | Key QML Options (Python Defaults) | Diagnostics |
|---|---|---|
| `mlClassificationBoosting` | `modelOptimization = "optimized"`, `noOfTrees = 100`, `maxTrees = 100`, `shrinkage = 0.1`, `interactionDepth = 1`, `minObservationsInNode = 10`, `baggingFraction = 50%` | `outOfBagImprovementPlot`, `deviancePlot`, `relativeInfluencePlot` |
| `mlClassificationDecisionTree` | `modelOptimization = "optimized"`, `minObservationsForSplit = 20`, `minObservationsInNode = 7`, `interactionDepth = 30`, `complexityParameter = 0.01`, `maxComplexityParameter = 1.0` | `splitsTable` (`splitsTreeTable = True`), `optimPlot`, `decisionTreePlot` |
| `mlClassificationKnn` | `modelOptimization = "optimized"`, `noOfNearestNeighbours = 3`, `maxNearestNeighbors = 10`, `weights = "rectangular"`, `distanceParameterManual = 2` (Euclidean vs. `1` Manhattan) | `errorVsKPlot`, `weightsPlot` |
| `mlClassificationLda` | `modelOptimization = "manual"`, `estimationMethod = "moment"` (`mle`, `covMve`, `t`); numeric predictors only | `coefficientsTable`, `priorTable`, `meanTable`, `manovaTable`, `boxTest`, `multicolTable`, `multinormalTable`, `matrixPlot` (`plotDensities`, `plotStatistics`) |
| `mlClassificationLogisticMultinomial` | `modelOptimization = "manual"`, `link = "logit"` (`probit`, `cloglog`, `cauchit`, `log` for binary), `intercept = True` | `coefTable` (`coefTableConfInt`, `coefTableConfIntLevel = 0.95`, `formula`) |
| `mlClassificationNaiveBayes` | `modelOptimization = "manual"`, `smoothingParameter = 0.0` | `tablePosterior` (per-feature conditional mean/SD or class probabilities) |
| `mlClassificationNeuralNetwork` | `modelOptimization = "optimized"`, `actfct = "sigmoid"`, `algorithm = "rprop+"`, `learningRate = 0.05`, `layers = [{"nodes": 1}]`, GA (`populationSize = 20`, `maxGenerations = 10`, `maxLayers = 10`, `maxNodes = 10`, `mutationRate = 10%`, `elitism = True`, `elitismProportion = 10%`) | `coefficientsTable`, `activationFunctionPlot`, `meanSquaredErrorPlot`, `networkGraph` |
| `mlClassificationRandomForest` | `modelOptimization = "optimized"`, `noOfTrees = 100`, `maxTrees = 100`, `noOfPredictors = "auto"`, `numberOfPredictors = 1`, `baggingFraction = 50%` | `treesVsModelErrorPlot`, `accuracyDecreasePlot`, `purityIncreasePlot` |
| `mlClassificationSvm` | `modelOptimization = "optimized"`, `weights = "linear"` (`radial`, `polynomial`, `sigmoid`), `cost = 1.0`, `maxCost = 5.0`, `degree = 3.0`, `gamma = 1.0`, `complexityParameter = 0.0` (`coef0`), `tolerance = 0.001` | `supportVectorsTable`, `optimPlot` |
| `mlPrediction` | `predictors`, `predictionsTable = True`, `fromIndex = 1`, `toIndex = 20`, `predictionsTableFeatures = False`, `tableShap = False` | Loaded Model summary, Predictions table (up to 500 rows), Additive Explanations (up to 20 rows), `target = "data"` column export |

---

## 3. Data Preprocessing, Scaling, Factor Encoding, Guardrails & Caching

1. **Leakage-free preprocessing:** `fit_feature_schema` computes means/SDs ($\mathrm{ddof} = 1$, zero-SD fallback $1.0$) and category maps strictly on `raw_train_df` before transforming validation and test rows.
2. **Factor-level preservation & D11 safety:** Target class levels and categorical predictor levels preserve original `jasp.factor_levels` order (never sorting alphabetically). Column tokens are decoded via `data.display_name(...)` and deduplicated if duplicate display labels occur.
3. **Guardrails:** Requires $\ge 6$ complete rows after listwise NA/non-finite exclusion and $\ge 2$ observed target classes; `testSetIndicator` requires $\ge 1$ test row and $\ge 3$ training rows; if a split yields $< 2$ classes in training, `_safe_class_split` performs a stratified fallback and records a footnote warning. `mlPrediction` verifies dataset slot binding (warning cleanly if `"data"` and `"model"` are swapped), verifies `jasp-ml-model-v1` + `blake3` checksum, and flags missing or unused feature columns.
4. **Content-addressed caching (`@jasp.step(cache="auto")`):** Every estimator fits inside its own dedicated cached step (`_step_fit_boosting_clf`, `_step_fit_decision_tree_clf`, `_step_fit_knn_clf`, `_step_fit_lda_clf`, `_step_fit_logistic_multinomial_clf`, `_step_fit_naive_bayes_clf`, `_step_fit_nn_clf`, `_step_fit_rf_clf`, `_step_fit_svm_clf`, `_step_score_new_data`), so toggling plots, confusion tables, or column exports reuses the cached fit instantaneously.

---

## 4. Output Tables, Plots & Footnotes

- **Model Summary Table:** Model-specific hyperparameters (`Trees`, `Shrinkage`, `Complexity penalty`, `Splits`, `Nearest neighbors`, `Linear Discriminants`, `Family`/`Link`, `Smoothing`, `Hidden Layers`/`Nodes`, `Features per split`, `Violation cost`, `Support Vectors`), `n(Train)`, optional `n(Validation)`, `n(Test)`, optional `Validation Accuracy`, `Test Accuracy`, and `OOB Accuracy` (Random Forest).
- **Shared Classification Outputs:** **Confusion Matrix** (counts or proportions, optional transpose), **Class Proportions** across splits, **Evaluation Metrics** (14 one-vs-rest metrics + support + Average/Total), **Feature Importance Metrics** (mean dropout loss), **Additive Explanations** (`Case`, `Predicted (prob)`, `Base`, feature contributions), **Data Split** bar chart, **ROC Curves Plot** (with per-class AUC legend), **Andrews Curves Plot** (up to 120 test observations), and **Decision Boundary Matrix** (36 $\times$ 36 grid on first two numeric predictors re-fit with the same model family).
- **Model-Specific Diagnostics:** Boosting OOB Improvement, Deviance, and Relative Influence plots; Decision Tree Splits table, Complexity accuracy curve, and node-link tree plot; KNN accuracy vs. $k$ and kernel weight plots; LDA Coefficients, Prior/Posterior, Class Means, MANOVA, Box's $M$, Multicollinearity, Mardia tables, and LD matrix plot; Logistic/Multinomial Regression Coefficients table (with optional CIs and equation footnote); Naive Bayes per-feature Posterior Statistics section; Neural Network Weights table (capped at 400 rows), Activation curve, GA generation accuracy plot, and Network Structure diagram; Random Forest OOB accuracy curve, Mean Decrease in Accuracy, and Total Increase in Node Purity plots; SVM Support Vectors table (capped at 200 rows) and Cost accuracy curve.

---

## 5. Known Differences vs. `jaspMachineLearning` R & Reference R Packages

| Area | `jaspMachineLearning` R + `gbm` / `rpart` / `kknn` / `MASS` / `e1071` / `neuralnet` / `randomForest` | `jasp-machine-learning` (Python NG) |
|---|---|---|
| **Model Serialization (`mlPrediction`)** | Saves/loads `.rds` binary files on host disk via `saveRDS` / `readRDS`. | Uses sandbox-safe, self-contained 1-row Polars/Arrow workspace datasets (`jasp-ml-model-v1`, zlib + base64 + `blake3`) passed via multi-dataset slots inside `.jasp` archives with zero host disk I/O. |
| **LDA Robust `t` & `covMve` Estimators** | `MASS::lda(method = "t")` fits multivariate $t$ ML via EM; `method = "mve"` uses minimum volume ellipsoid. | `covMve` uses `sklearn.covariance.MinCovDet` (Ledoit–Wolf fallback); `t` is approximated via Ledoit–Wolf eigenvalue shrinkage (`shrinkage = "auto"`), documented via a table footnote. |
| **Neural Network Training & Activations** | `neuralnet` trains with `rprop+`/`rprop-`/`sag`/`slr` and supports custom differentiable activation functions and SSE loss. | Uses `sklearn.neural_network.MLPClassifier` (cross-entropy loss; `lbfgs` for $n \le 400$, `adam` for $n > 400$, `sgd` for `backprop`), mapping the 16 JASP activations onto `identity`/`logistic`/`tanh`/`relu` with a footnote when approximated, and caps GA search to keep runtime responsive. |
| **Naive Bayes & Binary Logistic** | `e1071::naiveBayes` and `stats::glm` / `VGAM::vglm`. | Pure-Python `MixedNaiveBayesClassifier` (Gaussian + Laplace categorical) and `BinaryGlmClassifier` (`jasp_stats.fit_glm_irls` with regularized L-BFGS-B fallback) plus `LogisticRegression` with exact block Fisher information SEs relative to the last class. |
| **Additive Explanations** | `DALEX::predict_parts(..., type = "shap")` Monte Carlo Shapley sampling. | Deterministic exact break-down sequential conditioning (`compute_additive_explanations`) guaranteeing $\mathrm{Base} + \sum_j \phi_j = \hat{p}_{\hat{c}}(x)$ without Monte Carlo jitter. |
| **Decision Boundary Matrix** | Plots all pairwise combinations of numeric features (`GGally`-style grid). | Plots a 2D decision boundary region map (`36 x 36` grid) on the first two numeric predictors with interactive hover tooltips. |
