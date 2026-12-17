# Applied Linear Algebra for Machine Learning

**Fuel efficiency prediction, eigenvalue algorithms, dimensionality reduction and spectral graph partitioning**

A two-part computational linear algebra project completed for **MT1004 — Linear Algebra**, FAST-NUCES Islamabad, Fall 2026. The aim was to implement the mathematical foundations of machine learning directly in Python, compare the methods with trusted library implementations, and investigate numerical stability and convergence.

**Tools:** Python · NumPy · Pandas · Matplotlib · Seaborn · Scikit-learn · Jupyter Notebook

| Part A: Fuel efficiency prediction | Part B: PCA and spectral partitioning |
| :---: | :---: |
| <img src="results/part-a/figures/actual-vs-predicted-mpg.png" alt="Actual vs predicted fuel efficiency" width="420"> | <img src="results/part-b/figures/pca-projection.png" alt="Two-dimensional PCA projection of the Wine dataset" width="420"> |

## Key results

| Experiment | Recorded result |
| --- | --- |
| Auto MPG regression | RMSE **3.2561 MPG**; test R² **0.7923** |
| QR decomposition | Orthogonality error ~3.11 × 10⁻¹⁵; reconstruction error ~5.82 × 10⁻¹⁵ |
| PCA on Wine | **66.53%** of variance retained using 3 of 13 features |
| Fisher LDA | Reduced 13 features to 2 discriminant directions; directions agreed with scikit-learn up to sign |
| Spectral partitioning | **128/130 (98.46%)** correctly grouped for the best tested k = 20 on the selected two-class sample |

The regression score is test-set R², not classification accuracy. The spectral result is agreement with known labels **on the 130 samples used to build the graph**, after aligning cluster labels; it is not an estimate of accuracy on unseen data.

## Part A — Linear regression from scratch

**Notebook:** [part_A.ipynb](notebooks/part_A.ipynb)

### Problem statement

Predict vehicle fuel efficiency (miles per gallon) using the Auto MPG dataset and compare three mathematical solutions for the same least-squares problem against scikit-learn.

### Methodology

1. Clean 398 observations by removing six rows with missing horsepower and dropping the car name identifier.
2. One-hot encode the origin category, omitting one reference column to avoid a singular design matrix with an intercept.
3. Split the 392 remaining observations into 313 training and 79 test samples with random seed 42. Standardize features using only the training statistics.
4. Solve the linear least-squares problem using:
   - **Normal equations:** solve (XᵀX)θ = Xᵀy without explicitly computing an inverse.
   - **QR decomposition:** implement modified Gram–Schmidt and triangular back substitution.
   - **Gradient descent:** implement iterative updates, examine the Hessian-based learning-rate bound, and compare standardized versus unstandardized features.
5. Verify the solutions using scikit-learn's LinearRegression. Compare performance, coefficients, execution time and residuals.

### Regression performance

| Method | MSE | RMSE (MPG) | MAE (MPG) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Normal equations | 10.602279 | 3.256114 | 2.462 | 0.792277 |
| QR decomposition | 10.602279 | 3.256114 | 2.462 | 0.792277 |
| Gradient descent | 10.602279 | 3.256114 | 2.462 | 0.792277 |
| Scikit-learn | 10.602279 | 3.256114 | 2.462 | 0.792277 |

All four methods agree to the displayed precision. QR avoids squaring the condition number: the recorded condition number of X was 12.2625, while that of XᵀX was 150.3665. Gradient descent illustrates how the learning rate and feature scaling influence convergence; the largest Hessian eigenvalue was 4.8991 and the corresponding theoretical upper bound on a stable learning rate was approximately 0.4082 for this objective.

| Learning-rate experiments | Standardization and convergence |
| :---: | :---: |
| <img src="results/part-a/figures/gradient-descent-convergence-divergence.png" alt="Convergence and divergence for different gradient descent learning rates" width="420"> | <img src="results/part-a/figures/standardization-comparison.png" alt="Standardized versus unstandardized gradient descent" width="420"> |

[Regression metrics (CSV)](results/part-a/regression-metrics.csv) · [Regression coefficients (CSV)](results/part-a/regression-coefficients.csv) · [All Part A figures](results/part-a/figures/)

## Part B — Eigenvalues, Rayleigh quotient and applications

**Notebook:** [part_B.ipynb](notebooks/part_B.ipynb)

### Problem statement

Use the Wine dataset (178 observations, 13 features, three classes) to study eigenvalue algorithms and apply them to covariance analysis, dimensionality reduction, supervised class separation and unsupervised graph partitioning.

### Implemented methods

| Task | Approach |
| --- | --- |
| Rayleigh quotient | Verify eigenvalue bounds on 10,000 random vectors and illustrate quadratic eigenvalue-estimation accuracy |
| Power iteration | Estimate the dominant eigenpair and investigate convergence |
| Rayleigh quotient iteration (RQI) | Solve shifted systems iteratively and examine the effect of starting vectors |
| PCA | Compute principal components manually using power iteration and deflation; verify against scikit-learn |
| Fisher's LDA | Form within-class and between-class scatter matrices, convert the generalized eigenproblem with Cholesky decomposition, and verify discriminant directions |
| Spectral partitioning | Build an undirected k-nearest-neighbour graph, form its Laplacian, and estimate the Fiedler vector using shifted power iteration with orthogonality to the constant vector |

### PCA results

| Component | Eigenvalue | Explained variance | Cumulative |
| --- | ---: | ---: | ---: |
| PC1 | 4.732437 | 36.20% | 36.20% |
| PC2 | 2.511081 | 19.21% | 55.41% |
| PC3 | 1.454242 | 11.12% | 66.53% |

The first three principal components reduce the 13-dimensional data to three dimensions, retaining 66.53% of the variance. The component directions agree closely with scikit-learn up to sign.

![Individual and cumulative explained variance of the first three components](results/part-b/figures/pca-explained-variance.png)

### PCA versus Fisher's LDA

PCA maximizes overall variance without class labels; Fisher LDA uses class labels to maximize between-class separation relative to within-class scatter. For this Wine dataset, the two-dimensional LDA projection shows clearer separation than the two-dimensional PCA projection.

![Side-by-side PCA and LDA projections of the Wine dataset](results/part-b/figures/pca-vs-lda.png)

### Spectral graph partitioning

Construct the graph using only standardized feature distances for the selected 130 samples from classes 0 and 1. The known labels select that subset and are used to evaluate the grouping afterward, not to construct graph edges or determine the partition.

| Neighbours (k) | Algebraic connectivity (λ₂) | Cut edges | Grouping agreement |
| ---: | ---: | ---: | ---: |
| 5 | 0.286688 | 20 | 96.15% |
| 10 | 0.961616 | 65 | 96.92% |
| 20 | 2.752253 | 156 | 98.46% |

All three tested graphs were connected. The best tested neighbourhood size was k = 20. This is a comparison on the chosen sample, not a held-out classification benchmark.

![Spectral partitions for k=5, k=10 and k=20](results/part-b/figures/spectral-partitions-by-k.png)

[PCA results (CSV)](results/part-b/pca-explained-variance.csv) · [PCA verification](results/part-b/pca-verification.csv) · [LDA verification](results/part-b/lda-verification.csv) · [Spectral comparison](results/part-b/spectral-comparison.csv) · [All Part B figures](results/part-b/figures/)

## Repository structure

```text
applied-linear-algebra-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── part_A.ipynb
│   └── part_B.ipynb
├── results/
│   ├── README.md
│   ├── part-a/
│   │   ├── figures/             # 9 original notebook plots
│   │   ├── regression-metrics.csv
│   │   └── regression-coefficients.csv
│   └── part-b/
│       ├── figures/             # 23 original notebook plots
│       ├── pca-explained-variance.csv
│       ├── pca-verification.csv
│       ├── lda-verification.csv
│       └── spectral-comparison.csv
└── docs/
    ├── Report.pdf
    └── verification.md
```

## Installation and usage

### Local setup (recommended: Python 3.12)

Open a terminal in the repository root. Use a dedicated environment.

```bash
conda create -n linear-algebra-ml python=3.12 pip -y
conda activate linear-algebra-ml
python -m pip install -r requirements.txt
python -m pip install notebook
python -m notebook
```

If you prefer a standard virtual environment on macOS/Linux, replace the Conda commands with:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install notebook
python -m notebook
```

In Jupyter, open each notebook inside the `notebooks/` directory and run all cells in order. Both notebooks retain their original data loaders. Part A uses Seaborn to fetch Auto MPG (internet access may be required the first time); Part B loads Wine directly from scikit-learn. No raw dataset files are bundled.

### Google Colab

Upload each notebook at [Google Colab](https://colab.research.google.com/) and run all cells. Part A fetches Auto MPG through Seaborn. Part B loads Wine from scikit-learn.

## Datasets and reproducibility

| Dataset | Samples | Role |
| --- | ---: | --- |
| [Auto MPG (UCI)](https://archive.ics.uci.edu/dataset/9/auto-mpg) | 398 raw / 392 cleaned | Regression |
| [Wine (UCI)](https://archive.ics.uci.edu/dataset/109/wine) | 178 | Eigenvalue analysis, PCA, LDA and spectral partitioning |

Part A uses `seaborn.load_dataset("mpg")` ([Seaborn data source](https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv)); Part B uses `sklearn.datasets.load_wine()`. Both datasets are credited to the UCI Machine Learning Repository. A random seed of 42 is used throughout the original notebooks for reproducibility. Timings and tiny floating-point differences can vary with the hardware and numerical libraries.

Both original notebooks were successfully executed cell by cell under Python 3.12. The notebooks, requirements file, and academic report are unchanged from the original submission. See the verification details for the exact numerical library versions used in testing.

[Verification details](docs/verification.md) · [Full academic report (PDF)](docs/Report.pdf)

## Team

FAST-NUCES Islamabad · School of Computing · BS Artificial Intelligence · MT1004 · Fall 2026

- Aftab Nafees
- Muhammad Omer
- Yaseen Ikram
- Muhammad Hussain

**Instructor:** Ma'am Nadia Batool

This was a team academic project. The included report documents the derivations, experimental results, figures and conclusions.
