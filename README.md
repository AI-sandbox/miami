# Miami

**Missingness Imputation via Adversarial Multichoice Iterations**

Miami is a scikit-learn-compatible Python framework for imputing missing values in tabular data. It fills numerical and categorical features while preserving observed entries. Its scoring objective favors completions that resemble observed data in distribution.

[Manuscript](#manuscript) · [Install](#install) · [Quick start](#quick-start) · [Results](#results)

## How it works

Miami initializes missing entries with nearest neighbors. It then builds candidate completions from values observed in the data and scores them with gradient-boosted trees trained to detect imputation. At each iteration, it uses those scores to select less detectable completions. Candidate generation uses observed values and donor rows, so it requires no learned neural generator.

![Miami initializes missing values, trains and evaluates a missingness scorer, then uses that scorer to select among candidate completions.](docs/figures/method-overview.png)

| Mode | What the scorer predicts |
| --- | --- |
| `mask` (default) | Whether each feature was imputed. The row score aggregates the feature-level probabilities. |
| `regressor` | The fraction of features in a row that were imputed. |

## Install

Miami requires Python 3.10 or later. Install it from GitHub.

```bash
python -m pip install "git+https://github.com/AI-sandbox/miami.git"
```

CPU is the default. For NVIDIA GPU execution, use `device="cuda:0"` with a CUDA-enabled XGBoost installation, RAPIDS cuML, and CuPy. The package provides `gpu-cu12` and `gpu-cu13` extras for compatible environments.

```bash
# Example for CUDA 12. Use gpu-cu13 for CUDA 13.
python -m pip install --extra-index-url https://pypi.nvidia.com \
  "miami-imputer[gpu-cu12] @ git+https://github.com/AI-sandbox/miami.git"
```

## Quick start

```python
import pandas as pd
from MiamiImputer import MIAMIImputer

X = pd.DataFrame({
    "age": [25, None, 40, 32, 36, 28],
    "city": ["Barcelona", "Girona", None, "Barcelona", "Girona", "Barcelona"],
})

imputer = MIAMIImputer(
    mode="mask",
    max_iter=3,
    n_estimators=30,
    n_codebook=32,
    n_exact_copy=32,
    random_state=42,
)
X_imputed = imputer.fit_transform(X)
```

Miami accepts pandas DataFrames, NumPy arrays, and rectangular lists. Use `np.nan`, `None`, or `pd.NA` for missing entries. DataFrames retain their index and columns, and arrays and lists return NumPy arrays. Text, boolean, and pandas categorical columns are detected automatically. For categories stored as numbers, pass their column names or indices through `categorical_features`. Each categorical feature needs at least one observed value during fitting.

Use `fit_transform(X_train)` to iteratively complete a training table, then `transform(X_new)` to complete new rows using the fitted initializer and scorer.

### Configuration

| Setting | What it controls |
| --- | --- |
| `mode`, `device` | Mask or Regressor scoring on CPU or NVIDIA GPU. |
| `max_iter`, `improvement_threshold` | Iteration budget and minimum relative score improvement for a correction. |
| `n_neighbors`, `n_codebook`, `n_exact_copy` | Nearest-neighbor initialization and the budgets for observed-value and donor-row candidates. |
| `n_estimators`, `max_depth`, `learning_rate` | XGBoost scorer capacity and training. |
| `column_auc_threshold`, `r2_threshold`, `use_knee` | Whether scorer performance supports further correction and when to stop. |

Options can also be passed through the `general`, `generator`, `discriminator`, and `knee` dictionaries. Grouped settings take precedence over their direct counterparts. See the [estimator API](src/MiamiImputer/miami_imputer.py) and the [CPU/GPU example](examples/cpu_gpu.py) for more.

## Manuscript

[Read the full manuscript (PDF)](docs/manuscript.pdf)

### Abstract

Most imputation methods are trained to minimize reconstruction error on missing entries, typically measured by root mean squared error. Although this objective yields accurate point estimates, it often produces imputed samples that do not follow the original data distribution, potentially inducing bias in downstream analyses. We introduce an iterative multi-choice imputation framework that explicitly favors imputations with low statistical divergence from the observed data distribution. For each incomplete sample, our method generates multiple candidate imputations and scores them with either a regressor that predicts the number of imputed features or a binary mask predictor that identifies which features appear imputed. At each iteration, the candidate predicted to contain the fewest imputed features is selected, thereby encouraging imputations that are less distinguishable from real observations. We provide an information-theoretic analysis showing that this heuristic reduces divergence between the imputed and original distributions. Experiments on diverse benchmarks and missingness mechanisms show that our approach improves distributional fidelity while preserving downstream predictive performance and feature-importance structure.

### Results

The experiments cover synthetic data and 12 real-world tabular datasets. On the tabular benchmark, the two Miami variants achieved the lowest average distributional ranks across four distance measures, three missingness mechanisms, and missingness rates of 20%, 40%, and 60%.

#### Synthetic examples

![Scatter plots comparing six imputation methods on three two-dimensional synthetic datasets.](docs/figures/synthetic-examples.png)

*Miami completions follow narrow structures and preserve distinct clusters in these synthetic examples.*

#### Distributional fidelity on tabular benchmarks

![Critical difference diagram with Miami Mask and Miami Regressor at the lowest average ranks.](docs/figures/distributional-ranks.png)

*Average ranks across Wasserstein distance, Henze–Penrose divergence, maximum mean discrepancy, and a classifier-based estimate of total variation. Lower ranks are better. Horizontal bars connect methods without a statistically significant difference in the post-hoc test.*

<p>
  <img src="docs/figures/ranks-by-missingness.png" alt="Rankings by distance measure under MCAR, MAR, and MNAR missingness." width="470">
</p>

*Benchmark ranks broken down by distance measure and missingness mechanism. Lower ranks are better.*

#### Robustness

<p>
  <img src="docs/figures/robustness.png" alt="Henze–Penrose divergence as the fraction of clean rows decreases and missingness increases." width="540">
</p>

*Henze–Penrose divergence with fewer fully observed anchor rows and under 70% to 90% missingness completely at random. Lower values are better.*

### Conclusions

We introduced Miami, an iterative multi-choice imputation framework that improves distributional fidelity by selecting candidate completions that are difficult to distinguish from observed data. Our theoretical analysis links residual imputation information to distributional divergence, giving an exact bound under representative clean anchors and an approximate bound when only a surrogate anchor is available. Empirically, Miami achieves the best average distributional ranks on the evaluated benchmarks under MCAR, MAR, and MNAR while preserving predictive performance and feature-importance structure, supporting distribution-aware imputation over reconstruction error alone.
