PME Project: Impact of AI Tools on Student Academic Performance

This project follows the PME Master Blueprint and contains an executed notebook plus helper scripts for testing and clustering.

Quick start (local):

1. Create a Python venv and activate it (PowerShell example):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run a quick load test:

```powershell
python scripts/test_load.py
```

4. Execute the notebook and embed outputs (recommended):

```powershell
python execute_notebook_with_outputs.py
```

Or open the notebook directly:

```powershell
jupyter lab
# then open pme_project/notebooks/pme_complete_project_notebook.ipynb
```

Notes & Reproducibility:

- The notebook now includes assumption checks (Shapiro/QQ), homoscedasticity tests (Levene, Breusch-Pagan), effect sizes (Cohen's d), Pearson CI (Fisher z), regression diagnostics (statsmodels OLS summary, coefficient CIs, VIF), and improved clustering visuals (PCA + optional t-SNE, centroids). 
- If `statsmodels` is not installed the notebook falls back to `sklearn` for regression and computes bootstrap CIs where possible.
- Use `requirements.txt` to reproduce the environment. For large notebooks or optional t-SNE, ensure sufficient memory and consider setting `run_tsne = False` in the clustering cell.

Project structure:
- `src/` : core modules (data loading, cleaning, EDA, modeling, viz)
- `notebooks/` : PME notebook (`pme_complete_project_notebook.ipynb`)
- `scripts/` : helper scripts (tests, runners)
- `requirements.txt` : Python dependencies

If you'd like, I can execute the notebook now and then produce a cell-by-cell improvement report highlighting exactly which cells to edit for a stronger PME deliverable.
