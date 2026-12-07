# Explainable Credit Default Prediction

## Project Overview

This project was developed for the Machine Learning course at IBA Karachi. It aims to predict credit card default using machine learning and explain individual predictions using LIME and SHAP.

## Dataset

The UCI Default of Credit Card Clients dataset contains 30,000 observations and 23 input features, including credit limits, demographic information, repayment history, bill amounts and previous payments.

Dataset source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Model Development

Three machine learning models were evaluated using five-fold stratified cross-validation and systematic hyperparameter tuning.

| Model | CV ROC-AUC | Test ROC-AUC | Test Accuracy |
|---|---:|---:|---:|
| Logistic Regression | 0.7276 | 0.7104 | 67.85% |
| Random Forest | 0.7851 | 0.7740 | 81.45% |
| LightGBM | 0.7841 | 0.7774 | 81.85% |

Random Forest was selected based on its highest cross-validation ROC-AUC.

## Explainability Results

LIME and SHAP were evaluated on 50 randomly selected held-out test observations.

| Metric | Mean | Median |
|---|---:|---:|
| LIME Fidelity | 0.188834 | 0.127775 |
| SHAP Reconstruction Error | 7.7785e-16 | 4.4062e-16 |
| Top-3 Feature Agreement | 75.33% | 66.67% |
| Directional Agreement | 100% | 100% |

The results demonstrate relatively strong feature agreement despite low LIME local fidelity. SHAP reconstructed the predicted probabilities with negligible numerical error.

## Application Features

- Individual credit default prediction
- Predicted class probabilities
- LIME and SHAP visualizations
- Local surrogate fidelity and prediction
- SHAP baseline and reconstruction error
- Feature and directional agreement
- Plain-language interpretation

## Installation

Python version: 3.14

Install the dependencies:

`python -m pip install -r requirements.txt`

## Reproducing the Experiments

Run the following scripts in order:

1. `01_EDA.py`
2. `02_Model_Training.py`
3. `03_Explainability_fixed.py`

Update any local file paths in the scripts to match your working directory.

## Running the Application

`python -m streamlit run app.py`

The application loads saved model and explainer artifacts without retraining the machine learning model.

## Limitations

The dataset represents Taiwanese credit card customers from 2005. The model may not generalize to other countries or contemporary lending environments. LIME exhibits low local fidelity for many observations. Neither LIME nor SHAP establishes causal relationships.

This application is intended for academic demonstration, not actual lending decisions.

## AI Declaration

ChatGPT was used to assist with Python implementation, debugging, explanation interpretation and application development.

## Deployment

Streamlit Community Cloud link will be added following successful deployment.