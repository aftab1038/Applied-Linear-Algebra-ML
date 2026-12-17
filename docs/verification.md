# Portfolio package verification

The notebook code was executed sequentially in a Python 3.12.16 environment with NumPy 2.3.5, Pandas 2.2.3, Matplotlib 3.10.8, Seaborn 0.13.2, and Scikit-learn 1.8.0, using a headless Matplotlib backend. The Jupyter graphical frontend itself was not run in the validation environment.

| Check | Result |
| --- | --- |
| Original Part A, all code cells | Passed |
| Original Part B, all code cells (file unchanged in the package) | Passed |
| Regression RMSE | 3.256114 MPG for all four implementations |
| Regression R² | 0.792277 for all four implementations |
| Part B explained variance ratios | 0.36198848, 0.19207490, 0.11123631 |
| Part B spectral grouping | k = 5: 96.153846%; k = 10: 96.923077%; k = 20: 98.461538% |
| Part B eigenvalue, residual, connectivity and group-size checks | All passed |

The package retains the original notebook outputs as evidence of the coursework. New executions can differ in elapsed time and extremely small numerical round-off. Both notebooks, the original requirements file and the original report are copied byte-for-byte. The original dataset loaders are preserved; no raw datasets are included.
