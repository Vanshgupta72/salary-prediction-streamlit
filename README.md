# Salary Prediction — Streamlit + Linear Regression

[![CI](https://github.com/Vanshgupta72/salary-prediction-streamlit/actions/workflows/python-ci.yml/badge.svg)](https://github.com/Vanshgupta72/salary-prediction-streamlit/actions/workflows/python-ci.yml)

A small end-to-end machine-learning project that predicts a salary estimate from **years of experience** and exposes the saved model through a Streamlit interface.

## What is included

- CSV loading with Pandas.
- Train/test split using a fixed random state.
- Linear Regression model from scikit-learn.
- Model evaluation calculations: MAE, MSE, RMSE, and R².
- Model serialization with Joblib.
- Streamlit input form for a single prediction.

## Repository structure

    .
    ├── data/
    │   └── Salary_dataset.csv
    ├── models/
    │   └── salary_model.pkl
    ├── MAIN.PY                 # Train/evaluate and save the model
    ├── app.py                  # Streamlit prediction interface
    ├── requirements.txt
    └── README.md

## Training and prediction workflow

```mermaid
flowchart TD
    A[Salary CSV] --> B[Pandas data loading]
    B --> C[Train / test split]
    C --> D[Linear Regression]
    D --> E[MAE, MSE, RMSE and R2]
    D --> F[Save model with Joblib]
    F --> G[Streamlit app]
    G --> H[Years of experience input]
    H --> I[Salary estimate]
```

This educational baseline uses one input feature: years of experience. Predictions should be interpreted within the limits of the supplied dataset.

## Setup (Windows PowerShell)

From the repository root:

    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Train / refresh the model

    python MAIN.PY

The script reads data/Salary_dataset.csv and saves the trained model at models/salary_model.pkl.

## Launch the app

    streamlit run app.py

Enter the number of years of experience and select **Predict salary**.

## Dataset and interpretation notes

- Input feature: YearsExperience
- Target: Salary
- The app displays the prediction in **dataset units**. The dataset metadata does not establish a currency, so the number should not be interpreted as INR or USD without verifying the source.
- The dataset is small and the model is a teaching baseline. Predictions are not a compensation benchmark and should not be used as a guarantee of an individual's salary.
- The training metrics are calculated by the script; no independently verified benchmark score is claimed in this README.

## Reproducibility and security

- Use a virtual environment and retain the dataset's original source and license.
- Only load Joblib / pickle files that you trust; deserializing untrusted model files can execute code.
- Do not commit credentials, private datasets, or personal information.

## Maintainer

[Vansh Gupta](https://github.com/Vanshgupta72)
