# Methods Card: Machine Learning Regression

> **Tier 2 Analysis Specification** — Documents the exact estimators, loss functions, regularization objectives, hyperparameter tuning loops, regression evaluation metrics, explainability algorithms, QML option mappings, and reference comparisons for all eight supervised regression analyses in `jasp-machine-learning`.

- **Analysis ID(s):** `mlRegressionBoosting`, `mlRegressionDecisionTree`, `mlRegressionKnn`, `mlRegressionLinear`, `mlRegressionNeuralNetwork`, `mlRegressionRandomForest`, `mlRegressionRegularized`, `mlRegressionSvm`
- **Source:** `python/modules/jasp-machine-learning/src/jasp_machine_learning/regression.py`, `_common.py`, `_model_artifact.py`, `_plots.py`
- **Core Packages & Tier 1 Chapters:** `jasp_stats` (`safe_mean_and_std`, `safe_corrcoef_pair`, `safe_mean`, `safe_std`), `scikit-learn` (`GradientBoostingRegressor`, `DecisionTreeRegressor`, `KNeighborsRegressor`, `LinearRegression`, `MLPRegressor`, `RandomForestRegressor`, `Ridge`, `Lasso`, `ElasticNet`, `SVR`), `scipy`, `blake3`; see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03: Linear Models, GLMs, LMMs & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspMachineLearning` + `gbm`, `rpart`, `kknn`, `stats` (`lm`), `neuralnet`, `randomForest`, `glmnet`, `e1071` (`svm`), `DALEX`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Evaluation Metrics & Explainability

Implemented in `compute_regression_metrics`, `compute_permutation_importance`, and `compute_additive_explanations` (`_common.py`). On the holdout test set of $n$ finite pairs $(y_i, \hat{y}_i)$:

```math
\begin{aligned}
\mathrm{MSE} &= \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2, \qquad
\mathrm{RMSE} = \sqrt{\mathrm{MSE}}, \qquad
\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i| \\
\mathrm{MSE}_{\mathrm{scaled}} &= \frac{1}{n}\sum_{i=1}^n \left(\frac{y_i - \bar{y}}{s_y} - \frac{\hat{y}_i - \bar{\hat{y}}}{s_{\hat{y}}}\right)^2, \qquad
\mathrm{MAPE} = \frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}} \left|\frac{y_i - \hat{y}_i}{y_i}\right|, \qquad
R^2_{\mathrm{eval}} = \left(\mathrm{Corr}(y, \hat{y})\right)^2
\end{aligned} \tag{1.1}
```

where $s_y, s_{\hat{y}}$ use $\mathrm{ddof} = 1$, $\mathcal{I} = \lbrace i : |y_i| > 10^{-12} \rbrace$, and `MAPE` is reported as a proportion (matching `jaspMachineLearning` R). Permutation importance computes mean test-set $\mathrm{RMSE}$ dropout loss over $B$ shuffles (default $50$, max $200$). Additive explanations apply sequential break-down conditioning over up to 100 training background rows, guaranteeing $\mathrm{Base} + \sum_j \phi_j = \hat{y}(x)$.

### 1.2 Per-Model Regression Algorithms

1. **Gradient Boosting (`mlRegressionBoosting`):** Fits `sklearn.ensemble.GradientBoostingRegressor` with three loss functions mapped from `distance`: `gaussian` $\to$ `squared_error`, `laplace` $\to$ `absolute_error`, and `tdist` $\to$ `huber`. Parameters include shrinkage learning rate $\eta \in [10^{-4}, 1]$, tree depth `interactionDepth`, `min_samples_leaf` (clamped to $\lfloor 0.5 n_{\mathrm{base}} \cdot \mathrm{subsample} \rfloor$ when needed), and `subsample` (`baggingFraction` $\in [0.1, 1.0]$). Optimized mode sweeps $t = 1, \dots, T_{\max}$ via `staged_predict` and picks $t^{\ast} = \arg\min_t \mathrm{MSE}_{\mathrm{val/CV}}(t)$.
2. **Decision Tree (`mlRegressionDecisionTree`):** Fits `sklearn.tree.DecisionTreeRegressor` minimizing within-node squared error impurity with cost-complexity pruning $R_\alpha(T) = \mathrm{MSE}(T) + \alpha |T|$ (`ccp_alpha`). Optimized mode selects $\alpha$ from up to 40 candidate values along `cost_complexity_pruning_path` $\cap [0, \alpha_{\max}]$ minimizing validation or CV MSE.
3. **K-Nearest Neighbors (`mlRegressionKnn`):** Fits `sklearn.neighbors.KNeighborsRegressor` with Minkowski distance $p \ge 1.0$ (`distanceParameterManual`: $1$ Manhattan, $2$ Euclidean, or general $p$) and picklable `JaspKnnKernel` supporting all 10 `kknn` kernels (`rectangular`, `triangular`, `epanechnikov`, `biweight`, `triweight`, `cos`, `inv`, `gaussian`, `rank`, `optimal`). Optimized mode searches $k \in \lbrace 1, \dots, k_{\max} \rbrace$ minimizing validation, k-fold CV, or LOO CV ($n \le 200$) MSE.
4. **Linear Regression (`mlRegressionLinear`):** Fits OLS or weighted least squares (`sklearn.linear_model.LinearRegression`, optional positive `weights` column, `drop_first = True`, optional `intercept = True`). With design matrix $Z$ (including constant column when `intercept = True`) and diagonal weight matrix $W$:

```math
\hat{\beta} = (Z^\top W Z)^+ Z^\top W y, \qquad
\widehat{\mathrm{Cov}}(\hat{\beta}) = \frac{\mathrm{RSS}}{n - \mathrm{rank}(Z)}\, (Z^\top W Z)^+, \qquad
R^2_{\mathrm{adj}} = 1 - (1 - R^2)\frac{n - \mathbb{I}(\text{intercept})}{n - \mathrm{rank}(Z)} \tag{1.2}
```

computing $t_j = \hat{\beta}_j / \mathrm{SE}(\hat{\beta}_j)$, two-sided $t$ p-values, and $(1 - \alpha)$ $t$ confidence intervals ($\mathrm{TSS} = \sum w_i y_i^2$ when `intercept = False`).
5. **Neural Network (`mlRegressionNeuralNetwork`):** Fits `sklearn.neural_network.MLPRegressor` (squared-error loss, supporting categorical features via one-hot encoding). Maps the 16 QML activation functions onto `identity`, `logistic`, `tanh`, or `relu` (`_NN_ACT_INFO`; exact analytical curves are plotted for all 16 in `activationFunctionPlot`), using `adam` for `backprop` or $n > 600$ and `lbfgs` otherwise, with `tol = clip(threshold * 1e-4, 1e-5, 1e-2)` and `max_iter` capped at 350 final / 90 GA search. Optimized mode runs a genetic algorithm (population $\le 8$, generations $\le 8$, layers $\le 4$, nodes $\le 16$, seeded with `(min(4, cap),)` and `(min(8, cap),)`) minimizing validation or at most 3-fold CV MSE.
6. **Random Forest (`mlRegressionRandomForest`):** Fits `sklearn.ensemble.RandomForestRegressor` (squared-error splits, `bootstrap = True`, `oob_score = (n_fit >= 5)`, `max_features` $= \lfloor\sqrt{p_{\mathrm{enc}}}\rfloor$ or manual, `max_samples = baggingFraction` $\in [0.1, 0.99]$). Internally normalizes targets when $\max |y| > 10^{15}$ or $< 10^{-15}$ to avoid criterion overflow. Sweeps up to 25 checkpoints via `warm_start = True`, minimizing validation or OOB MSE. Node purity importance scales `feature_importances_` by training $\mathrm{TSS}$; accuracy decrease measures 8-permutation MSE increase on the validation (or training) set.
7. **Regularized Linear Regression (`mlRegressionRegularized`):** Fits penalized least squares on numeric predictors (with optional positive `weights` and `intercept`):

```math
\min_{\beta_0, \beta} \; \frac{1}{2 n} \sum_{i=1}^n w_i \left(y_i - \beta_0 - x_i^\top \beta\right)^2 + \lambda \left(\alpha \|\beta\|_1 + \frac{1 - \alpha}{2}\|\beta\|_2^2\right) \tag{1.3}
```

dispatching `LinearRegression` when $\lambda \le 10^{-12}$, `Ridge` ($\alpha = 0$), `Lasso` ($\alpha = 1$, `max_iter = 3000`), or `ElasticNet` ($0 < \alpha < 1$, `max_iter = 3000`). Note that `Ridge` minimizes $\sum w_i (y_i - \hat{y}_i)^2 + \lambda \lVert \beta \rVert_2^2$ directly without the $1/(2n)$ factor (matching `sklearn.linear_model.Ridge`). Evaluates a 35-point descending log-spaced $\lambda$ grid via internal k-fold CV (10 folds for Ridge, 5 for Lasso/ElasticNet, or `noOfFolds` in CV mode) to compute $\lambda_{\min} = \arg\min_\lambda \mathrm{CV\ MSE}(\lambda)$ and the 1-SE rule $\lambda_{\mathrm{1SE}} = \max\lbrace \lambda : \mathrm{CV\ MSE}(\lambda) \le \mathrm{CV\ MSE}(\lambda_{\min}) + \mathrm{SE}(\lambda_{\min}) \rbrace$, selecting `optMin`, `opt1SE`, or `manual`.
8. **Support Vector Machine (`mlRegressionSvm`):** Fits `sklearn.svm.SVR` (epsilon-insensitive tube loss $\max(0, |y_i - \hat{y}_i| - \epsilon)$, default $\epsilon = 0.01$, `max_iter = 5000`) with `linear`, `radial` (`rbf`), `polynomial` (`poly`, degree $d$), and `sigmoid` kernels. Optimized mode scans a **22-point log-spaced grid** $C \in [\min(0.01, 0.01 C_{\max}), \max(0.02, C_{\max})]$ minimizing validation or CV MSE.

---

## 2. QML Option Mapping & Defaults

### Shared Supervised Regression Options (`RegressionBaseOptions`)

| UI / QML Option | Python Field | Default | Role |
|---|---|---|---|
| `target`, `predictors`, `scaleVariables`, `setSeed`, `seed` | `target`, `predictors`, `scale_variables`, `set_seed`, `seed` | `""`, `[]`, `True`, `False`, `1` *(effective `42`)* | Continuous target, features, training-only Z-scoring, deterministic RNG seed. |
| `holdoutData`, `testDataManual`, `testSetIndicatorVariable`, `modelValid`, `validationDataManual`, `noOfFolds` | `holdout_data`, `test_data_manual`, `test_set_indicator_variable`, `model_valid`, `validation_data_manual`, `no_of_folds` | `"holdoutManual"`, `20%`, `""`, `"validationManual"`, `20%`, `5` | Holdout split and validation/CV scheme for tuned models. |
| `validationMeasures`, `featureImportanceTable*`, `tableShap*`, `dataSplitPlot`, `predictedPerformancePlot` | `validation_measures`, `feature_importance_*`, `table_shap`, `from_index`, `to_index`, `data_split_plot`, `predicted_performance_plot` | Tables/plots `False`; permutations `50`; explain rows `1..5` | Shared regression evaluation table, explainability tables, and diagnostic plots. |
| `addPredictions`, `predictionsColumn`, `addIndicator`, `testIndicatorColumn`, `saveModel`, `saveModelTitle` | `add_predictions`, `predictions_column`, `add_indicator`, `test_indicator_column`, `save_model`, `save_model_title` | All `False` / `""` | Exports scale predictions column, holdout indicator column, and workspace `TrainedModelArtifact` dataset. |

### Per-Model Hyperparameter & Diagnostic Options

| Analysis ID | Key QML Options (Python Defaults) | Diagnostics |
|---|---|---|
| `mlRegressionBoosting` | `modelOptimization = "optimized"`, `distance = "gaussian"` (`laplace`, `tdist`), `noOfTrees = 100`, `maxTrees = 100`, `shrinkage = 0.1`, `interactionDepth = 1`, `minObservationsInNode = 10`, `baggingFraction = 50%` | `outOfBagImprovementPlot`, `deviancePlot`, `relativeInfluencePlot` |
| `mlRegressionDecisionTree` | `modelOptimization = "optimized"`, `minObservationsForSplit = 20`, `minObservationsInNode = 7`, `interactionDepth = 30`, `complexityParameter = 0.01`, `maxComplexityParameter = 1.0` | `splitsTable`, `optimPlot`, `decisionTreePlot` |
| `mlRegressionKnn` | `modelOptimization = "optimized"`, `noOfNearestNeighbours = 3`, `maxNearestNeighbors = 10`, `weights = "rectangular"`, `distanceParameterManual = 2.0` ($\ge 1.0$) | `errorVsKPlot`, `weightsPlot` |
| `mlRegressionLinear` | `modelOptimization = "manual"`, `weights = ""` (optional WLS column), `intercept = True` | `coefTable` (`coefTableConfInt`, `coefTableConfIntLevel = 0.95`, `formula`) |
| `mlRegressionNeuralNetwork` | `modelOptimization = "optimized"`, `actfct = "sigmoid"`, `algorithm = "rprop+"`, `learningRate = 0.05`, `threshold = 1.0`, `layers = [{"nodes": 1}]`, GA (`populationSize = 20`, `maxGenerations = 10`, `maxLayers = 10`, `maxNodes = 10`, `mutationRate = 10%`, `elitism = True`, `elitismProportion = 10%`) | `coefficientsTable`, `meanSquaredErrorPlot`, `activationFunctionPlot`, `networkGraph` |
| `mlRegressionRandomForest` | `modelOptimization = "optimized"`, `noOfTrees = 100`, `maxTrees = 100`, `noOfPredictors = "auto"`, `numberOfPredictors = 1`, `baggingFraction = 50%` | `treesVsModelErrorPlot`, `accuracyDecreasePlot`, `purityIncreasePlot` |
| `mlRegressionRegularized` | `modelOptimization = "optMin"` (`opt1SE`, `manual`), `penalty = "lasso"` (`ridge`, `elasticNet`), `alpha = 0.5`, `lambda = 1.0`, `weights = ""`, `intercept = True`, `convergenceThreshold = 1e-7`; numeric predictors only | `coefTable` (`formula`), `variableTrace` (`variableTraceLegend`), `lambdaEvaluation` (`lambdaEvaluationLegend`) |
| `mlRegressionSvm` | `modelOptimization = "optimized"`, `weights = "linear"` (`radial`, `polynomial`, `sigmoid`), `cost = 1.0`, `maxCost = 5.0`, `epsilon = 0.01`, `degree = 3.0`, `gamma = 1.0`, `complexityParameter = 0.0`, `tolerance = 0.001` | `supportVectorsTable` (first 50), `optimPlot` |

---

## 3. Data Preprocessing, Scaling, Factor Encoding, Guardrails & Caching

1. **Leakage-free feature scaling & encoding:** `fit_feature_schema` computes training-set means and SDs ($\mathrm{ddof} = 1$, constant-feature fallback $1.0$) and factor levels (`jasp.factor_levels`) strictly on training rows. `mlRegressionLinear` uses `drop_first = True` (reference coding); tree/forest/boosting/KNN/NN/SVM models use full one-hot encoding (`drop_first = False`); `mlRegressionRegularized` coerces predictors as numeric (`numeric_predictors_only = True`).
2. **Guardrails:** Listwise complete-case filtering requires $\ge 6$ complete rows (and strictly positive finite weights if `weights` is assigned). `testSetIndicator` requires $\ge 1$ test row and $\ge 3$ training rows. Boosting clamps `min_samples_leaf` to fit bagged sample sizes with a footnote; Random Forest rescales extreme targets ($> 10^{15}$ or $< 10^{-15}$) internally; Linear Regression uses `np.linalg.pinv` for rank-deficient designs and leaves SE/$t$/$p$ blank when $\mathrm{df}_{\mathrm{res}} \le 0$.
3. **Content-addressed caching (`@jasp.step(cache="auto")`):** Each of the 8 regression models runs inside a dedicated cached step (`_fit_boosting_step`, `_fit_decision_tree_step`, `_fit_knn_step`, `_fit_linear_step`, `_fit_neural_network_step`, `_fit_random_forest_step`, `_fit_regularized_step`, `_fit_svm_step`), decoupling expensive hyperparameter tuning from plots, explainability tables, and column/model exports.

---

## 4. Output Tables, Plots & Footnotes

- **Model Summary Table:** Reports model-specific hyperparameters (`Trees`, `Shrinkage`, `Loss function`, `Complexity penalty`, `Splits`, `Nearest neighbors`, `Weights`, `Distance`, `Hidden Layers`, `Nodes`, `Features per split`, `Penalty`, $\alpha$, $\lambda$, `Violation cost`, `Support Vectors`), split counts (`n(Train)`, optional `n(Validation)`, `n(Test)`), optional `Validation MSE`, `Test MSE`, plus `OOB Error` (Random Forest) or `R²` and `Adjusted R²` (Linear Regression).
- **Shared Regression Outputs:** **Evaluation Metrics** (`MSE`, `MSE (scaled)`, `RMSE`, `MAE / MAD`, `MAPE`, `R²`), **Feature Importance Metrics** (mean RMSE dropout loss), **Additive Explanations** (`Case`, `Predicted`, `Base`, feature contributions), **Data Split** bar chart, **Predictive Performance Plot** (observed vs. predicted scatter with 45-degree identity line), and optional workspace `TrainedModelArtifact` export (`report.output_dataset`) feeding directly into `mlPrediction`.
- **Model-Specific Diagnostics:** Boosting OOB Improvement, Deviance/MSE, and Relative Influence (%) plots; Decision Tree Splits table, Complexity MSE curve, and node-link tree plot; KNN MSE vs. $k$ and kernel weight plots; Linear Regression Coefficients table (SE, $t$, $p$, optional CIs, equation footnote); Neural Network Weights table, GA Generation MSE or Training Loss plot, Activation curve, and Network Structure diagram; Random Forest OOB/Validation MSE curve, Mean Decrease in Accuracy (MSE increase), and Total Increase in Node Purity plots; Regularized Regression Coefficients table, Variable Trace (`log(lambda)` vs. coefficients), and Lambda Evaluation (CV MSE $\pm 1 \mathrm{SE}$ with $\lambda_{\min}$ and $\lambda_{\mathrm{1SE}}$) plots; SVM Support Vectors table (capped at 50 rows) and Cost MSE curve.

---

## 5. Known Differences vs. `jaspMachineLearning` R & Reference R Packages

| Area | `jaspMachineLearning` R + `gbm` / `glmnet` / `rpart` / `kknn` / `neuralnet` / `randomForest` / `e1071` | `jasp-machine-learning` (Python NG) |
|---|---|---|
| **Boosting `tdist` Loss** | `gbm::gbm(..., distribution = "tdist")` fits Student $t$ negative log-likelihood gradient boosting. | Maps `tdist` to `GradientBoostingRegressor(loss = "huber")` (robust Huber loss) while keeping `gaussian` $\to$ `squared_error` and `laplace` $\to$ `absolute_error`. |
| **Regularized Regression Penalty Scaling** | `glmnet::cv.glmnet` minimizes $\frac{1}{2n}\mathrm{RSS} + \lambda \bigl(\alpha \lVert \beta \rVert_1 + \frac{1 - \alpha}{2}\lVert \beta \rVert_2^2\bigr)$ uniformly across Ridge, Lasso, and Elastic Net. | Uses `sklearn.linear_model.Lasso` / `ElasticNet` (same $1/(2n)$ scaling) and `sklearn.linear_model.Ridge` (unnormalized $\mathrm{RSS} + \lambda \lVert \beta \rVert_2^2$ scaling, with a data-adaptive $\lambda$ grid), so Ridge $\lambda$ magnitudes differ by a factor of $2n$ while CV predictions and trace behavior match. |
| **Neural Network Solver & Activations** | `neuralnet` uses RPROP (`rprop+`/`rprop-`) with arbitrary differentiable activations. | Uses `sklearn.neural_network.MLPRegressor` (`lbfgs` for $n \le 600$, `adam` for $n > 600$ or `backprop`), mapping the 16 QML activation options onto `identity`/`logistic`/`tanh`/`relu` (with a footnote when approximated) and capping GA population/generations for responsiveness. |
| **SVM Cost Optimization Grid** | `e1071::svm` tunes cost over a linear sequence up to `maxCost`. | Scans a 22-point geometric (log-spaced) grid from $\min(0.01, 0.01 C_{\max})$ to $C_{\max}$, providing finer resolution at small violation costs. |
| **Random Forest Extreme Targets** | `randomForest::randomForest` operates directly on raw $y$. | Internally rescales $\lvert y \rvert_{\max} > 10^{15}$ or $< 10^{-15}$ during fitting and rescales predictions and MSE back to original units to prevent floating-point criterion overflow. |
