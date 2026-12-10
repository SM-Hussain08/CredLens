# CredLens

Explainable Credit Risk Intelligence — Introduction to Machine Learning, Project 2.

We aim to predict next-month credit card default and compare how LIME and SHAP explain individual predictions. This is an academic prototype, not a lending decision system.

## Dataset
UCI Default of Credit Card Clients: https://archive.ics.uci.edu/dataset/350
30,000 observations and 23 original predictors. Our initial plan uses 19 financial predictors, excluding ID and four demographic variables. We will confirm feature quality during EDA.

## Setup (Windows PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/download_data.py
```
If requirements-lock.txt is available, use the matching Windows Python 3.13 lock file for reproducibility. Other platforms may need their own resolved dependencies.

## Planned workflow
Download data → EDA → stratified train/test split → preprocessing inside CV → Logistic Regression, Random Forest and XGBoost → model selection on CV → held-out evaluation → saved model and explainers → explanation experiments → Streamlit deployment.

## Current status
Project scaffold and dataset downloader are provided. Model training, explanations, and deployment are not implemented yet. See TASKS.md.

## Collaboration
Create a branch for each module, commit changes and open a pull request. Do not commit virtual environments, secrets or large generated files. Publish deployment artifacts or provide retrieval instructions before submission.

## Attribution
Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
