# Unsupervised Clustering (`jasp-machine-learning`)

- **Analysis ID(s):** `mlClusteringDensityBased`, `mlClusteringFuzzyCMeans`, `mlClusteringHierarchical`, `mlClusteringKMeans`, `mlClusteringModelBased`, `mlClusteringRandomForest`
- **Python Source File(s):** [`clustering.py`](../../src/jasp_machine_learning/clustering.py), [`_common.py`](../../src/jasp_machine_learning/_common.py), [`_plots.py`](../../src/jasp_machine_learning/_plots.py)
- **Core Packages & Tier 1 Chapters:** `jasp_stats` (`safe_mean_and_std`, `safe_corrcoef_pair`, `safe_std`), `jasp_graphs` (`fft_gaussian_kde`), `scikit-learn` (`DBSCAN`, `KMeans`, `GaussianMixture`, `RandomForestClassifier`, `NearestNeighbors`, `TSNE`, `calinski_harabasz_score`, `silhouette_samples`), `scipy` (`scipy.cluster.hierarchy.linkage`, `fcluster`, `dendrogram`, `scipy.spatial.distance.pdist`, `cdist`, `squareform`, `scipy.sparse.csr_matrix`); see Tier 1 [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 02: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)
- **Reference R Implementation:** `jaspMachineLearning` (`commonMachineLearningClustering.R` and `mlClustering*.R`) + `dbscan`, `e1071` (`cmeans`), `stats` (`hclust`, `kmeans`), `cluster` (`pam`, `clara`, `silhouette`), `mclust` (`Mclust`), `randomForest`, `fpc` (`cluster.stats`), `Rtsne`, `flexclust`

---

## 1. Statistical Models, Estimators & Formulas

Let $X \in \mathbb{R}^{n \times p}$ denote the complete-case numeric feature matrix ($p \ge 2$, $n \ge 3$) after optional feature standardization (`scaleVariables = True` by default). Cluster assignments are encoded as integers $c_i \in \lbrace 1, \dots, K \rbrace$ (plus $c_i = 0$ reserved for noise observations in `mlClusteringDensityBased`).

### 1.1 Shared Heterogeneity, Information Criteria, Silhouette & Evaluation Metrics

Implemented in `_ss_matrix`, `_compute_cluster_ss_and_ic`, `_compute_silhouettes`, `_select_optimal_k`, and `_step_compute_validation_metrics` in `clustering.py`.

#### Within-, Between-, and Total Sum of Squares & Information Criteria

For each cluster $C_c = \lbrace i : c_i = c \rbrace$ ($c = 1, \dots, K$) with cluster centroid $\bar{x}_c = \frac{1}{|C_c|} \sum_{i \in C_c} x_i$ and overall mean $\bar{x}$ (computed over active non-noise rows $I_{\mathrm{act}} = \lbrace i : c_i > 0 \rbrace$ when `exclude_zero=True` in DBSCAN, and over all $n$ rows otherwise):

```math
\mathrm{WSS}_c = \sum_{i \in C_c} \| x_i - \bar{x}_c \|_2^2, \qquad \mathrm{TWSS} = \sum_{c=1}^{K} \mathrm{WSS}_c, \qquad \mathrm{TSS} = \sum_{i \in I_{\mathrm{act}}} \| x_i - \bar{x} \|_2^2 \tag{1.1}
```

```math
\mathrm{BSS} = \max(0,\, \mathrm{TSS} - \mathrm{TWSS}), \qquad R^2 = \begin{cases} \mathrm{clip}(\mathrm{BSS} / \mathrm{TSS},\, 0,\, 1) & \text{if } \mathrm{TSS} > 10^{-15}, \\ 0 & \text{if } K = 1 \text{ and } \mathrm{TSS} \le 10^{-15}, \\ \mathrm{NA} & \text{otherwise.} \end{cases} \tag{1.2}
```

In the `Cluster Information` table, each cluster's **Explained proportion within-cluster heterogeneity** is $\mathrm{WSS}_c / \mathrm{TWSS}$ (or $0$ if $\mathrm{TWSS} \le 10^{-15}$). Matching `jaspMachineLearning`, the summary and $K$ sweep information criteria across all six clustering engines (including Model-Based GMM's Model Summary and outer $K$ selection) use the Euclidean sum-of-squares criterion:

```math
\mathrm{AIC} = \mathrm{TWSS} + 2\, p\, K, \qquad \mathrm{BIC} = \mathrm{TWSS} + \ln(\max(1, n))\, p\, K \tag{1.3}
```

(both set to $0$ when $K = 0$).

#### Silhouette Width & Optimal $K$ Selection

For $2 \le K_{\mathrm{uniq}} < n$, observation-level silhouettes $s_i$ are computed via `sklearn.metrics.silhouette_samples` using the model's distance metric (Euclidean by default, Manhattan for hierarchical Manhattan, or precomputed Pearson correlation distance $1 - r(x_i, x_j)$ when selected in DBSCAN or Hierarchical):

```math
s_i = \frac{b_i - a_i}{\max(a_i,\, b_i)}, \qquad \bar{s} = \frac{1}{n} \sum_{i=1}^{n} s_i, \qquad \bar{s}_c = \frac{1}{|C_c|} \sum_{i \in C_c} s_i \tag{1.4}
```

where $a_i$ is the mean intra-cluster distance from $x_i$ to other points in its cluster and $b_i$ is the minimum mean distance from $x_i$ to points in any other cluster (when DBSCAN detects noise points, label $0$ participates in `silhouette_samples` as an additional group while `cluster_silhouettes` reports $\bar{s}_1, \dots, \bar{s}_K$ and noise displays `0.0`). If fewer than $2$ unique labels exist (or $K_{\mathrm{uniq}} \ge n$), $\bar{s}$ and all $\bar{s}_c$ return $0$.

When `modelOptimization = "optimized"`, the engine sweeps $K \in \lbrace 2, \dots, K_{\max,\mathrm{eff}} \rbrace$ and `_select_optimal_k` chooses:
- $\arg\min_K \mathrm{BIC}(K)$ when `modelOptimizationMethod = "bic"` (default),
- $\arg\min_K \mathrm{AIC}(K)$ when `modelOptimizationMethod = "aic"`,
- $\arg\max_K \bar{s}(K)$ when `modelOptimizationMethod = "silhouette"`.

#### External-Style Internal Evaluation Metrics (`validationMeasures`)

`_step_compute_validation_metrics` replicates the six Euclidean metrics from `fpc::cluster.stats` on active non-noise observations $I_{\mathrm{act}} = \lbrace i : c_i > 0 \rbrace$ (requiring at least 2 active clusters and $n_{\mathrm{act}} > K$):

```math
d_{\max} = \max_{\substack{i < j \\ c_i = c_j}} \| x_i - x_j \|_2, \qquad d_{\min} = \min_{\substack{i < j \\ c_i \neq c_j}} \| x_i - x_j \|_2, \qquad \mathrm{Dunn} = \frac{d_{\min}}{d_{\max}} \tag{1.5}
```

```math
\gamma_{\mathrm{Pearson}} = \mathrm{corr}\!\left(\lbrace \| x_i - x_j \|_2 \rbrace_{i<j},\; \lbrace \mathbb{I}(c_i \neq c_j) \rbrace_{i<j}\right) \tag{1.6}
```

```math
H = -\sum_{c=1}^{K} \frac{n_c}{n_{\mathrm{act}}} \ln\!\left(\max\!\left(\frac{n_c}{n_{\mathrm{act}}},\, 10^{-15}\right)\right), \qquad \mathrm{CH} = \frac{\mathrm{BSS} / (K - 1)}{\mathrm{TWSS} / (n_{\mathrm{act}} - K)} \tag{1.7}
```

Calinski–Harabasz is computed via `sklearn.metrics.calinski_harabasz_score` and $H$ uses all $n_{\mathrm{act}}$ active rows; for $n_{\mathrm{act}} > 1500$, the $O(n^2)$ pairwise metrics ($d_{\max}$, $d_{\min}$, $\gamma_{\mathrm{Pearson}}$, Dunn) are evaluated on a deterministic stratified subsample of 1,500 rows (seed `42`) with an explanatory footnote. Note that Davies–Bouldin is not included in the Evaluation Metrics table.

#### Pairwise Pearson Correlation Distance

Used by DBSCAN (`distance = "correlatedDensities"`) and Hierarchical Clustering (`distance = "pearsonCorrelation"`), `_correlation_distance_matrix` centers each observation row across the $p$ features and computes:

```math
D_{ij}^{\mathrm{corr}} = 1 - \mathrm{clip}\!\left(\frac{(x_i - \bar{x}_{i\cdot})^\top (x_j - \bar{x}_{j\cdot})}{\| x_i - \bar{x}_{i\cdot} \|_2 \, \| x_j - \bar{x}_{j\cdot} \|_2},\, -1,\, 1\right) \in [0, 2] \tag{1.8}
```

with zero-variance rows ($\lVert x_i - \bar{x}_{i\cdot} \rVert_2 \le 10^{-12}$) assigned distance $1.0$ to all other observations and $D_{ii}^{\mathrm{corr}} = 0$.

---

### 1.2 Density-Based Clustering (`mlClusteringDensityBased`)

Implemented in `_step_fit_dbscan` and `_step_dbscan_kdist`.

- **Algorithm:** `sklearn.cluster.DBSCAN(eps=max(1e-6, eps), min_samples=max(1, min_core_points), metric=...)`. Distance options map via `_normalize_dbscan_distance`: `"normalDensities"` (default) $\to$ Euclidean, `"correlatedDensities"` $\to$ precomputed $D^{\mathrm{corr}}$ from Eq. (1.8), plus `"manhattan"`/`"cityblock"`/`"l1"` and `"cosine"`.
- **Density connectivity:** Observation $x_i$ is a core point if $|\lbrace j : d(x_i, x_j) \le \varepsilon \rbrace| \ge \mathrm{minPts}$. Density-reachable core points and their border neighbors form clusters; remaining points are noise. Scikit-learn labels (`-1` noise, `0..K-1` clusters) are remapped sequentially to `0` (`"Noisepoints"`) and `1..K`. DBSCAN is always manual (no $K$ sweep).
- **k-Distance Plot & Maximum Curvature Knee (`_step_dbscan_kdist`):** Deduplicates rows rounded to 12 decimal places ($m$ unique rows), sets $k_{\mathrm{used}} = \max(1, \min(\mathrm{minPts}, m - 1))$, computes each point's distance $d_{(k_{\mathrm{used}})}(i)$ to its $k_{\mathrm{used}}$ nearest neighbor (excluding itself via `NearestNeighbors(n_neighbors=k_used + 1)`), sorts in ascending order $d_{[1]} \le \dots \le d_{[m]}$, and when $m \ge 5$ and $d_{[m]} - d_{[1]} > 10^{-12}$ detects the non-recursive Kneedle maximum-curvature point on normalized coordinates $u_i = (i - 1)/(m - 1)$ and $v_i = (d_{[i]} - d_{[1]})/(d_{[m]} - d_{[1]})$:

```math
i^{\ast} = \arg\max_{i \in \lbrace 1, \dots, m \rbrace} (u_i - v_i), \qquad \hat{\varepsilon}_{\mathrm{knee}} = d_{[i^{\ast}]} \tag{1.9}
```

---

### 1.3 Fuzzy C-Means Clustering (`mlClusteringFuzzyCMeans`)

Implemented in `_fit_single_fcm` and `_step_fit_fuzzy_cmeans` as a pure NumPy/SciPy vectorized Bezdek Fuzzy C-Means solver.

- **Objective:** Given fuzziness exponent $m = \max(1.0, \text{fuzzinessParameter})$, minimize:

```math
J_m(U, V) = \sum_{i=1}^{n} \sum_{c=1}^{K} u_{ic}^m \, \| x_i - v_c \|_2^2 \quad \text{subject to} \quad u_{ic} \ge 0,\; \sum_{c=1}^{K} u_{ic} = 1 \tag{1.10}
```

- **Alternating updates:** Initialized via deterministic k-means++ seeding (`_kmeans_pp_init`, `n_init = 5` for manual mode and `n_init = 3` inside the $K$ sweep, retaining the lowest $J_m$). For $m \le 1 + 10^{-6}$, the update degrades cleanly to crisp nearest-centroid assignment. For $m > 1 + 10^{-6}$, let $d_{ic}^2 = \lVert x_i - v_c \rVert_2^2$ and $d_{i,\min}^2 = \min_c d_{ic}^2$:
  - If any $d_{ic}^2 \le 10^{-12}$, membership is split uniformly across all coincident centers for row $i$.
  - Otherwise, log-ratio stabilized exponentiation avoids overflow/underflow:

```math
\log w_{ic} = \mathrm{clip}\!\left(-\frac{1}{m - 1} \ln\!\left(\frac{d_{ic}^2}{\max(d_{i,\min}^2,\, 10^{-15})}\right),\; -700,\, 0\right), \qquad u_{ic} = \frac{\exp(\log w_{ic})}{\sum_{l=1}^{K} \exp(\log w_{il})} \tag{1.11}
```

```math
v_c = \frac{\sum_{i=1}^{n} u_{ic}^m \, x_i}{\sum_{i=1}^{n} u_{ic}^m} \tag{1.12}
```

- **Empty-center repair, convergence & hard-label guarantee:** If $\sum_i u_{ic}^m \le 10^{-12}$, center $v_c$ is re-seeded to the observation with maximum $\min_l d_{il}^2$. Iterations stop when $\max_{i,c} |u_{ic}^{(t)} - u_{ic}^{(t-1)}| < 10^{-5}$ or after `maxNumberIterations`. Final rows of $U$ are strictly normalized to sum to 1 (`soft_memberships`), and hard labels are $c_i = \arg\max_c u_{ic} + 1$. If high fuzziness $m$ leaves any cluster $c$ with zero hard members, the non-singleton observation with highest $u_{ic}$ is reassigned to $c$ so all $K$ clusters are non-empty.

---

### 1.4 Hierarchical Clustering (`mlClusteringHierarchical`)

Implemented in `_step_fit_hierarchical`, `_map_hierarchical_linkage`, and `_normalize_hierarchical_distance`.

- **Dissimilarity & Linkage:** Computes condensed pairwise distances once using Euclidean (`pdist(..., "euclidean")`), Manhattan (`pdist(..., "cityblock")`), or Pearson correlation distance Eq. (1.8) (`squareform(D_corr)`), clipping non-finite values to $1.0$ and negative values to $0.0$. Builds a single agglomerative linkage matrix $Z \in \mathbb{R}^{(n-1)\times 4}$ via `scipy.cluster.hierarchy.linkage(d_cond, method=scipy_link)` mapping QML linkage names as:
  - `average` $\to$ `"average"` (UPGMA)
  - `single` $\to$ `"single"` (nearest neighbor)
  - `complete` $\to$ `"complete"` (farthest neighbor)
  - `centroid` $\to$ `"centroid"` (UPGMC)
  - `median` $\to$ `"median"` (WPGMC)
  - `wardD`, `wardD2`, `ward.D`, `ward.D2`, `ward` $\to$ `"ward"` (Ward's minimum-variance criterion)
  - `mcquitty`, `weighted` $\to$ `"weighted"` (WPGMA)
- **Tree Cutting & Optimization:** For fixed $K$ or each candidate $K \in \lbrace 2, \dots, K_{\max,\mathrm{eff}} \rbrace$ (without recomputing $Z$), cuts $Z$ via `scipy.cluster.hierarchy.fcluster(Z, t=K, criterion="maxclust")` and sequentially remaps labels to $1 \dots K_{\mathrm{act}}$.
- **Dendrogram Cut Height (`plot_dendrogram`):** Draws U-shaped merge segments from `scipy.cluster.hierarchy.dendrogram(Z, no_plot=True)` (truncated with `truncate_mode="lastp", p=40` when $n > 40$) and overlays a dashed horizontal cut line at the midpoint merge height:

```math
h_{\mathrm{cut}}(K) = \frac{1}{2}\left(Z_{n - K,\, 3} + Z_{n - K + 1,\, 3}\right) \tag{1.13}
```

using 1-based merge indexing (corresponding to Python `0.5 * (Z[-K + 1, 2] + Z[-K, 2])`).

---

### 1.5 Model-Based Clustering (`mlClusteringModelBased`)

Implemented in `_fit_best_gmm_for_k`, `_extract_gmm_variances_and_covs`, and `_step_fit_model_based`.

- **Gaussian Mixture Density:** Models $x_i \in \mathbb{R}^p$ as a $K$ component multivariate normal mixture:

```math
p(x_i \mid \Theta) = \sum_{c=1}^{K} \pi_c \, \mathcal{N}(x_i \mid \mu_c, \Sigma_c), \qquad \pi_c \ge 0,\; \sum_{c=1}^{K} \pi_c = 1 \tag{1.14}
```

- **EM Estimation & Regularization Backoff:** Fitted with `sklearn.mixture.GaussianMixture(n_components=K, covariance_type=cov_type, max_iter=max_iter, n_init=3, reg_covar=reg, random_state=seed)`. If covariance Cholesky decomposition fails, `_fit_best_gmm_for_k` automatically backs off across diagonal ridge values `reg_covar` $\in \lbrace 10^{-6}, 10^{-4}, 10^{-2} \rbrace$.
- **Covariance Parameterization Mapping:** All 14 `mclust` three-letter model codes map onto scikit-learn's 4 covariance structures (`_MCLUST_TO_SKLEARN_COV`):
  - `EII`, `VII` $\to$ `"spherical"` ($\Sigma_c = \sigma_c^2 I_p$, reported as `VII`)
  - `EEI`, `VEI`, `EVI`, `VVI` $\to$ `"diag"` ($\Sigma_c = \mathrm{diag}(\sigma_{c1}^2, \dots, \sigma_{cp}^2)$, reported as `VVI`)
  - `EEE` $\to$ `"tied"` ($\Sigma_c = \Sigma$, reported as `EEE`)
  - `VEE`, `EVE`, `VVE`, `EEV`, `VEV`, `EVV`, `VVV` $\to$ `"full"` (unconstrained $\Sigma_c$, reported as `VVV`)
  - When `modelName = "auto"`, all four covariance types (`spherical`, `diag`, `tied`, `full`) are fitted for a fixed $K$, and the structure minimizing scikit-learn's likelihood-based BIC,

```math
\mathrm{BIC}_{\mathrm{GMM}}(K, \text{cov}) = -2 \sum_{i=1}^{n} \ln p(x_i \mid \hat{\Theta}) + d_{\mathrm{params}} \ln n, \tag{1.15}
```

  is selected for that $K$. The outer $K$ sweep across $K \in \lbrace 2, \dots, K_{\max,\mathrm{eff}} \rbrace$ then chooses optimal $K$ via the shared WSS-based AIC/BIC Eq. (1.3) or mean silhouette Eq. (1.4). Posterior component responsibilities $\gamma_{ic} = \pi_c \mathcal{N}(x_i \mid \hat{\mu}_c, \hat{\Sigma}_c) / \sum_l \pi_l \mathcal{N}(x_i \mid \hat{\mu}_l, \hat{\Sigma}_l)$ (`predict_proba`, strictly row-normalized) provide `soft_memberships`, and hard labels are $c_i = \arg\max_c \gamma_{ic} + 1$.

---

### 1.6 Neighborhood-Based Clustering (`mlClusteringKMeans`)

Implemented in `_fit_single_kmeans_family`, `_fit_single_kmedians`, `_pam_from_distance_matrix`, `_fit_single_kmedoids`, and `_step_fit_kmeans`, dispatching on `centers`:

1. **K-Means (`centers = "means"`, default):** Minimizes $\mathrm{TWSS} = \sum_{c=1}^{K} \sum_{i \in C_c} \lVert x_i - \mu_c \rVert_2^2$ via `sklearn.cluster.KMeans(n_clusters=K, n_init=min(n_init, 50), max_iter=max_iter, algorithm=sk_algo, random_state=seed)` where `"MacQueen"` maps to `"elkan"` and `"Hartigan-Wong"`, `"Lloyd"`, or `"Forgy"` map to `"lloyd"`.
2. **K-Medians (`centers = "medians"`):** Custom vectorized $L_1$ solver minimizing $\sum_{c=1}^{K} \sum_{i \in C_c} \lVert x_i - m_c \rVert_1$ across `min(n_init, 50)` restarts seeded with Manhattan k-means++ (`_kmeans_pp_init(..., metric="manhattan")`). Each iteration assigns points to their nearest center under `cityblock` distance, repairs any empty cluster by moving the non-singleton observation farthest from its assigned center, updates each center to the coordinate-wise median $m_{cj} = \mathrm{median}\lbrace x_{ij} : i \in C_c \rbrace$, and stops when assignments stabilize and $\lVert m^{(t)} - m^{(t-1)} \rVert_\infty \le 10^{-7}$ (or at `max_iter`).
3. **K-Medoids (`centers = "medoids"`):** Minimizes $\sum_{i=1}^{n} d(x_i, x_{m(c_i)})$ over actual data points $m_1, \dots, m_K \in \lbrace 1, \dots, n \rbrace$ using Euclidean or Manhattan (`cityblock`) distance:
   - **PAM** (default when `algorithm != "clara"` and $n \le 500$): Deterministic BUILD initialization selects the first medoid minimizing $\sum_i D_{im}$ and greedily adds medoids maximizing total distance reduction $\sum_i \max(d_i^{\mathrm{curr}} - D_{ih}, 0)$. Each start runs Phase 1 alternating Voronoi-medoid updates (up to 25 iterations) followed by Phase 2 vectorized greedy PAM swaps (up to 50 swaps when $n \le 350$, subsampling at most 150 non-medoid candidates per sweep if needed), plus up to $\min(n_{\mathrm{init}} - 1, 4)$ extra random restarts (capped at 5 total starts).
   - **CLARA** (when `algorithm = "clara"` or automatically triggered for $n > 500$): Draws $S = \max(5, \min(T_{\max}, 25))$ random subsamples (where $T_{\max}$ is `max_iter`) of size $s = \min(n, \max(40 + 2K, 2K + 5))$, runs single-start PAM (`max_swaps = 20`) on each subsample, scores the resulting medoids on the full $n$ observations, and keeps the minimum-cost medoid set.

---

### 1.7 Random Forest Clustering (`mlClusteringRandomForest`)

Implemented in `_rf_leaf_proximity`, `_step_fit_random_forest`, and `_step_rf_permutation_importance` following the Breiman / Shi & Horvath **Addcl1** unsupervised Random Forest paradigm:

1. **Synthetic Contrast Data (Addcl1):** Constructs $X_{\mathrm{syn}} \in \mathbb{R}^{n \times p}$ by independently permuting each column of $X$, stacks $X_{\mathrm{comb}} = [X; X_{\mathrm{syn}}] \in \mathbb{R}^{2n \times p}$ with binary labels $y_{\mathrm{comb}} = (0, \dots, 0, 1, \dots, 1)^\top$, and fits `sklearn.ensemble.RandomForestClassifier(n_estimators=clip(numberOfTrees, 10, 2000), random_state=seed, n_jobs=1)`.
2. **Exact Leaf Co-Occurrence Proximity & Ward Hierarchical Cut:** Passes real data $X$ through all $T$ fitted trees (`leaves = rf.apply(X)`), builds the sparse indicator matrix $H \in \lbrace 0, 1 \rbrace^{n \times L}$ (`scipy.sparse.csr_matrix`), and computes the exact pairwise proximity and dissimilarity matrices:

```math
P = \frac{1}{T} H H^\top \in [0, 1]^{n \times n}, \qquad D_{ij} = \mathrm{clip}(1 - P_{ij},\, 0,\, 1), \qquad D_{ii} = 0 \tag{1.16}
```

   The condensed dissimilarity matrix is clustered with **Ward hierarchical linkage** (`scipy.cluster.hierarchy.linkage(d_cond, method="ward")`) and cut via `fcluster(..., criterion="maxclust")` for fixed $K$ or optimized $K \in \lbrace 2, \dots, K_{\max,\mathrm{eff}} \rbrace$.
3. **Soft Memberships:** Row-normalized mean proximity from each observation $i$ to every cluster $c = 1, \dots, K$:

```math
\tilde{u}_{ic} = \frac{1}{|C_c|} \sum_{j \in C_c} P_{ij}, \qquad u_{ic} = \frac{\tilde{u}_{ic}}{\sum_{l=1}^{K} \tilde{u}_{il}} \tag{1.17}
```

4. **Feature Importance (`featureImportanceTable`):** Reports both **Mean decrease in Gini** (`rf.feature_importances_` from the real-vs-synthetic discriminator) and **Mean decrease in accuracy** (`_step_rf_permutation_importance`), which fits a real-vs-synthetic `RandomForestClassifier` with `n_estimators = clip(numberOfTrees, 10, 100)` and averages accuracy drop over $B = \mathrm{clip}(\mathrm{featureImportancePermutations}, 1, 50)$ permutations per column of $X_{\mathrm{comb}}$ (seed `seed + 7919`).

---

### 1.8 Shared 2D t-SNE Embedding & Visualization Formulas

- **t-SNE (`_step_compute_tsne`):** Deduplicates rows rounded to 12 decimals (requires $n_{\mathrm{uniq}} \ge 5$). Fits `sklearn.manifold.TSNE(n_components=2, perplexity=min(30, max(2, (n_uniq - 1) // 3)), init="pca" if p >= 2 else "random", learning_rate="auto", method="barnes_hut" if n_uniq >= 15 else "exact", random_state=seed, max_iter=500)` and maps coordinates back to duplicate rows via `inverse_ordered`. Computed once and shared between `tsneClusterPlot` and `addTsneCoordinates`.
- **95% Cluster Ellipses (`addEllips` in `plot_cluster_matrix`):** For each pair of features and cluster with $\ge 3$ observations, plots the eigen-decomposed 95% bivariate Gaussian contour $\bar{x}_c + Q \Lambda^{1/2} \sqrt{\chi^2_{2, 0.95}} (\cos\theta, \sin\theta)^\top$ with $\chi^2_{2, 0.95} = 5.9915$ over 49 angles $\theta \in [0, 2\pi]$.
- **Cluster Density Curves (`plot_cluster_densities` & matrix diagonal):** Evaluates Gaussian kernel density estimates via `jasp_graphs.fft_gaussian_kde(..., n_grid=128)` for clusters with $\ge 2$ observations and positive sample SD (`ddof = 1`), interpolated onto an 80-point (or 50-point diagonal) grid spanning $\pm$ 15% (or $\pm$ 10%) beyond the feature range.
- **Cluster Mean Error Bars (`plot_cluster_means`):** Plots $\bar{x}_{cj} \pm \mathrm{SE}_{cj}$ where $\mathrm{SE}_{cj} = s_{cj} / \sqrt{n_c}$ (`ddof = 1`, $0$ for singletons).

---

## 2. QML Option Mapping & Defaults

### 2.1 Shared Clustering Options (`ClusteringBaseOptions` + `_ClusteringOptions`)

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `predictors` | `predictors` | `[]` | Numeric features ($\ge 2$ required; `jasp.Vars(min_numeric_levels=1)`). |
| `scaleVariables` | `scale_variables` | `True` | Z-score standardizes each feature using `ddof = 1` before clustering. |
| `modelOptimization` / `manual` / `optimized` | `model_optimization` / `manual` / `optimized` | `"optimized"` (`"manual"` in DBSCAN) | Fixed $K$ vs. automated sweep $K \in \lbrace 2, \dots, K_{\max} \rbrace$. |
| `manualNumberOfClusters` | `manual_number_of_clusters` | `3` | Fixed cluster count $K$ in manual mode (clamped to $[2, K_{\mathrm{upper}}]$). |
| `modelOptimizationMethod` | `model_optimization_method` | `"bic"` | Sweep objective: `"bic"`, `"aic"`, or `"silhouette"`. |
| `maxNumberOfClusters` | `max_number_of_clusters` | `10` | Upper bound $K_{\max}$ for optimization sweep. |
| `setSeed` / `seed` | `set_seed` / `seed` | `False` / `1` | RNG seed (`seed` if `setSeed=True`, else deterministic `42`). |
| `tableClusterInformation` | `table_cluster_information` | `True` | Emit Cluster Information table (overridden to `True` in `_ClusteringOptions`). |
| `tableClusterInformationWithinSumOfSquares` | `table_cluster_information_within_ss` | `True` | Include per-cluster $\mathrm{WSS}_c$ column. |
| `tableClusterInformationSilhouetteScore` | `table_cluster_information_silhouette` | `False` | Include per-cluster silhouette $\bar{s}_c$ column (overridden to `False` in `_ClusteringOptions`). |
| `tableClusterInformationCentroids` | `table_cluster_information_centroids` | `False` | Append `Center <feature>` columns (shown for K-Means family & Fuzzy C-Means). |
| `tableClusterInformationBetweenSumOfSquares` | `table_cluster_information_between_ss` | `False` | Append $\mathrm{BSS}$ footnote to Cluster Information table. |
| `tableClusterInformationTotalSumOfSquares` | `table_cluster_information_total_ss` | `False` | Append $\mathrm{TSS}$ footnote to Cluster Information table. |
| `validationMeasures` | `validation_measures` | `False` | Emit 6-metric Euclidean Evaluation Metrics table Eq. (1.5)–(1.7). |
| `tableClusterMeans` | `table_cluster_means` | `False` | Emit per-cluster Mean & SD (`ddof = 1`) table across features. |
| `elbowMethodPlot` | `elbow_method_plot` | `False` | Plot WSS, AIC, BIC vs. $K$ with optimal $K$ rule (optimized mode only). |
| `tsneClusterPlot` / `tsneClusterPlotLabels` / `tsneClusterPlotLegend` | `tsne_cluster_plot` / `_labels` / `_legend` | `False` / `False` / `True` | 2D t-SNE scatter colored by cluster, optional case labels & legend. |
| `matrixPlot` / `addEllips` | `matrix_plot` / `add_ellips` | `False` / `False` | Pairwise scatter matrix (up to 5 features) with diagonal KDEs & 95% ellipses. |
| `clusterMeanPlot` / `clusterMeanPlotBarPlot` / `clusterMeanPlotSingleFigure` | `cluster_mean_plot` / `_bar_plot` / `_single_figure` | `False` / `True` / `True` | Cluster mean $\pm 1 \mathrm{SE}$ bar or point/line plot(s). |
| `clusterDensityPlot` / `clusterDensityPlotSingleFigure` | `cluster_density_plot` / `_single_figure` | `False` / `True` | Cluster FFT Gaussian KDE curves (faceted single figure or per feature). |
| `addPredictions` / `predictionsColumn` | `add_predictions` / `predictions_column` | `False` / `""` | Export nominal cluster label column via `report.output_column`. |
| `addSoftMemberships` / `softMembershipsColumn` | `add_soft_memberships` / `soft_memberships_column` | `False` / `""` | Export $K$ scale columns `<prefix>_1..K` (Fuzzy C-Means, GMM, Random Forest). |
| `addTsneCoordinates` / `tsneCoordinatesColumn` | `add_tsne_coordinates` / `tsne_coordinates_column` | `False` / `""` | Export 2 scale columns `<prefix>_1`, `<prefix>_2` from cached t-SNE. |

### 2.2 Per-Model Options

| Analysis ID | UI / QML Option | Python Field | Default | Role / Accepted Values |
|---|---|---|---|---|
| `mlClusteringDensityBased` | `epsilonNeighborhoodSize` | `epsilon_neighborhood_size` | `2.0` | Neighborhood radius $\varepsilon$ (`max(1e-6, eps)`). |
| `mlClusteringDensityBased` | `minCorePoints` | `min_core_points` | `5` | Minimum core neighborhood count `min_samples` ($\ge 1$). |
| `mlClusteringDensityBased` | `distance` | `distance` | `"normalDensities"` | `"normalDensities"` (Euclidean), `"correlatedDensities"` ($1 - r$), `"manhattan"`, `"cosine"`. |
| `mlClusteringDensityBased` | `kDistancePlot` | `k_distance_plot` | `False` | Emit sorted k-NN distance plot with $\varepsilon$ and Kneedle knee rules. |
| `mlClusteringFuzzyCMeans` | `maxNumberIterations` | `max_number_iterations` | `25` | Maximum alternating FCM iterations per restart. |
| `mlClusteringFuzzyCMeans` | `fuzzinessParameter` | `fuzziness_parameter` | `2.0` | Fuzziness exponent $m \ge 1.0$. |
| `mlClusteringHierarchical` | `distance` | `distance` | `"euclidean"` | `"euclidean"`, `"manhattan"`, or `"pearsonCorrelation"` ($1 - r$). |
| `mlClusteringHierarchical` | `linkage` | `linkage` | `"average"` | `"average"`, `"single"`, `"complete"`, `"centroid"`, `"median"`, `"wardD"`/`"wardD2"`, `"mcquitty"`. |
| `mlClusteringHierarchical` | `dendrogram` | `dendrogram` | `False` | Emit Vega-Lite dendrogram (truncated at 40 leaves if $n > 40$). |
| `mlClusteringModelBased` | `modelName` | `model_name` | `"auto"` | `"auto"` or any of 14 `mclust` codes mapped to `spherical`/`diag`/`tied`/`full`. |
| `mlClusteringModelBased` | `maxNumberIterations` | `max_number_iterations` | `25` | Maximum EM iterations (`GaussianMixture.max_iter`). |
| `mlClusteringModelBased` | `tableModelParameters` | `table_model_parameters` | `False` | Emit `Estimated Model Parameters` section (weights, means, variances, covariances if $p \le 8$). |
| `mlClusteringKMeans` | `centers` | `centers` | `"means"` | `"means"` (K-Means), `"medians"` (L1 K-Medians), or `"medoids"` (PAM / CLARA). |
| `mlClusteringKMeans` | `algorithm` | `algorithm` | `"Hartigan-Wong"` | K-Means: `"MacQueen"` $\to$ `elkan`, others $\to$ `lloyd`; K-Medoids: `"pam"` or `"clara"`. |
| `mlClusteringKMeans` | `distance` | `distance` | `"euclidean"` | Distance for K-Medoids (`"euclidean"` or `"manhattan"`). |
| `mlClusteringKMeans` | `maxNumberIterations` | `max_number_iterations` | `25` | Max iterations (K-Means/K-Medians) or CLARA subsamples (`clip(max_iter, 5, 25)`). |
| `mlClusteringKMeans` | `noOfRandomSets` | `no_of_random_sets` | `25` | Random restarts (`n_init`, capped at 50 for K-Means/K-Medians, 5 for PAM). |
| `mlClusteringRandomForest` | `numberOfTrees` | `number_of_trees` | `1000` | Unsupervised RF trees (`clip(numberOfTrees, 10, 2000)`; capped at 100 for permutation importance). |
| `mlClusteringRandomForest` | `featureImportanceTable` | `feature_importance_table` | `False` | Emit Gini & permutation accuracy feature importance table. |
| `mlClusteringRandomForest` | `featureImportancePermutations` | `feature_importance_permutations` | `50` | Permutations per feature (`clip(n_perm, 1, 50)`). |

---

## 3. Data Preprocessing, Scaling, Guardrails & Caching

- **Feature projection & listwise exclusion (`prepare_clustering_data` in `_common.py`):** Projects only `opts.predictors` via `data.select(pred_toks)`, converts each column to numeric (`jasp.series_to_numeric`), and drops any row containing null or non-finite values. Tracks original `base_row_ids` so all exported columns align cleanly with the source dataset even when rows are excluded.
- **Standardization:** When `scaleVariables = True`, each column is Z-scored using sample mean and `ddof = 1` standard deviation (`safe_mean_and_std`); constant columns ($\mathrm{SD} \le 10^{-12}$ or non-finite) use divisor `1.0` to avoid division by zero. All clustering fits, `Cluster Means`, `Cluster Information`, centroids, and plots operate on `prep.X` (scaled when `scaleVariables = True`, raw otherwise).
- **Guardrails & empty-report fallbacks:**
  - Fewer than 2 predictors or fewer than 3 complete rows returns an empty `Model Summary` table with an explanatory footnote (`_empty_clustering_report`).
  - Upper bound on $K$: $K_{\mathrm{upper}} = \max(2, \min(n - 1, n_{\mathrm{uniq}}))$ for K-Means family and Fuzzy C-Means; $\max(2, n - 1)$ for Hierarchical, GMM, and Random Forest.
  - DBSCAN degeneracy: `zero_mark` ($K = 0$) and `one_mark` ($K = 1$ with 0 noise) emit targeted footnotes advising parameter adjustment on `clusters`.
  - GMM convergence failure raises `ValueError`, caught cleanly into an empty summary report.
  - Pairwise validation metrics stratify-subsample to 1,500 active rows when $n_{\mathrm{act}} > 1500$; `plot_cluster_matrix` caps displayed features at `max_features = 5`; `plot_dendrogram` truncates to `lastp = 40` when $n > 40$; t-SNE requires $\ge 5$ unique rows.
  - D11 column tokens are decoded via `data.display_name` (features) and `jasp.decode` (export column prefixes); node IDs use static or integer-indexed keys so no D11 token can leak.
- **Step Caching (`@jasp.step(cache="auto")`):** Each heavy computation is isolated into its own content-addressed step keyed only on `prep.X` and algorithmic scalars — `_step_fit_dbscan`, `_step_dbscan_kdist`, `_step_fit_fuzzy_cmeans`, `_step_fit_hierarchical`, `_step_fit_model_based`, `_step_fit_kmeans`, `_step_fit_random_forest`, `_step_rf_permutation_importance`, `_step_compute_validation_metrics`, and `_step_compute_tsne`. Toggling tables, plots, or export options reuses cached model fits and cached t-SNE coordinates without recomputation.

---

## 4. Output Tables, Plots & Footnotes

- **Tables:**
  1. `Model Summary: <Method>` — single-row summary (`Clusters`, `N`, `R²`, `AIC`, `BIC`, `Silhouette`). Footnotes indicate optimization criterion (`AIC`/`BIC`/`silhouette`), boundary optimum warning ($K = K_{\max,\mathrm{eff}}$), unstandardized features (`scaleVariables = False`), excluded missing observations, DBSCAN 0-cluster / 1-cluster warnings, GMM covariance structure description, and t-SNE export errors.
  2. `Cluster Information` — per-cluster `Cluster` (with `"Noisepoints"` row first in DBSCAN when $n_{\mathrm{noise}} > 0$), `Size`, `Explained proportion within-cluster heterogeneity`, optional `Within sum of squares`, optional `Silhouette score`, and optional `Center <feature>` columns (K-Means family and Fuzzy C-Means). Optional footnotes report `Between Sum of Squares` and `Total Sum of Squares`.
  3. `Evaluation Metrics` (`validationMeasures`) — `Maximum diameter`, `Minimum separation`, `Pearson's γ`, `Dunn index`, `Entropy`, and `Calinski-Harabasz index`, with footnotes noting Euclidean basis, 1,500-row subsampling when triggered, or $< 2$ cluster inapplicability.
  4. `Cluster Means` (`tableClusterMeans`) — overtitled `Mean` and `SD` (`ddof = 1`, `None` for singletons) per feature for each cluster (and `"Noisepoints"` when present).
  5. `Estimated Model Parameters` (`mlClusteringModelBased`, `tableModelParameters`) — section containing `Mixing Probabilities`, `Component Means`, `Component Variances`, and (for `"full"`/`"tied"` models when $p \le 8$) `Shared Covariance Matrix` or per-component `Covariance Matrix for Component c`.
  6. `Feature Importance` (`mlClusteringRandomForest`, `featureImportanceTable`) — sorted descending by `Mean decrease in Gini`, alongside `Mean decrease in accuracy` with a footnote reporting the capped permutation count $\min(B, 50)$.
- **Plots (all theme-free Vega-Lite v6 via Altair with `clip=True`):**
  - `Elbow Method Plot` (optimized mode: WSS, AIC, BIC lines with dashed vertical line at optimal $K$).
  - `K-Distance Plot` (DBSCAN: sorted k-NN curve with dashed horizontal rules at selected $\varepsilon$ and Kneedle maximum curvature).
  - `t-SNE Cluster Plot` (2D scatter with deterministic `cluster_order`, optional case-ID text labels and legend).
  - `Cluster Matrix Plot` (2-feature scatter or $p \times p$ grid up to 5 features with diagonal FFT KDEs and optional 95% ellipses).
  - `Cluster Mean Plot` (grouped bar or line+error-bar single figure, or separate per-feature figures with $\pm 1 \mathrm{SE}$ rules).
  - `Cluster Density Plot` (faceted single figure or per-feature translucent FFT KDE areas).
  - `Dendrogram` (Hierarchical: U-shaped merge segments with dashed horizontal cut line at Eq. (1.13)).
- **Column Exports (`report.output_column`):** Nominal cluster predictions (`predictionsColumn`), scale soft memberships `<prefix>_1..K` (Fuzzy C-Means, GMM, Random Forest), and scale t-SNE coordinates `<prefix>_1`, `<prefix>_2`.

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

| Topic | Python `jasp-machine-learning` | Reference `jaspMachineLearning` R & CRAN Packages |
|---|---|---|
| **GMM covariance family** | Maps all 14 `mclust` model names onto `sklearn.mixture.GaussianMixture`'s 4 covariance structures (`spherical`, `diag`, `tied`, `full`) with automatic `reg_covar` backoff (`1e-6`, `1e-4`, `1e-2`). | `mclust::Mclust` fits all 14 eigenvalue-decomposed covariance parameterizations (`EII` through `VVV`). |
| **Random Forest proximity clustering** | Uses Ward hierarchical linkage (`scipy.cluster.hierarchy.linkage(..., method="ward")`) on $D = 1 - P$ from `sklearn.ensemble.RandomForestClassifier` Addcl1 leaf co-occurrence; permutation importance caps trees at 100 and permutations at 50. | `jaspMachineLearning` uses `randomForest::randomForest` proximity followed by `cluster::pam` (or hierarchical cut depending on version) and full OOB permutation importance from `randomForest`. |
| **K-Means algorithms** | `sklearn.cluster.KMeans` maps `MacQueen` to `elkan` and `Hartigan-Wong`/`Lloyd`/`Forgy` to `lloyd`, with `n_init` capped at 50; K-Medians uses a custom vectorized L1 solver with k-means++ seeding. | `stats::kmeans` implements exact Hartigan–Wong, Lloyd, Forgy, and MacQueen; K-Medians uses `flexclust::kcca(..., family=kccaFamily("kmedians"))`. |
| **K-Medoids (PAM / CLARA)** | Custom vectorized BUILD + Voronoi-medoid + greedy swap PAM (swaps for $n \le 350$, non-medoid sample cap 150) and auto-CLARA for $n > 500$ (`max_iter` mapped to 5–25 subsamples). | `cluster::pam` runs exhaustive BUILD+SWAP without the $n \le 350$ swap cap; `cluster::clara` exposes explicit `samples` and `sampsize` controls. |
| **Hierarchical Ward linkage** | Both `wardD` and `wardD2` map to SciPy `linkage(..., method="ward")` (squared-distance Ward.D2 convention). | `stats::hclust` distinguishes `method = "ward.D"` (unsquared Lance–Williams update) from `method = "ward.D2"`. |
| **Fuzzy C-Means initialization** | Pure NumPy vectorized Bezdek FCM initialized with deterministic k-means++ (`n_init = 5` manual, `3` optimized) and post-fit empty-cluster repair. | `e1071::cmeans` uses random initial membership/center seeding without k-means++ restarts. |
| **Pairwise validation metrics & t-SNE** | Stratifies pairwise Euclidean metrics (`d_max`, `d_min`, Pearson's $\gamma$, Dunn) at 1,500 rows for large $n$; t-SNE uses `sklearn.manifold.TSNE` (`max_iter = 500`, `init = "pca"` when $p \ge 2$). | `fpc::cluster.stats` computes the full $n \times n$ distance matrix; `Rtsne::Rtsne` uses Barnes–Hut C++ with random initialization and default 1,000 iterations. |
