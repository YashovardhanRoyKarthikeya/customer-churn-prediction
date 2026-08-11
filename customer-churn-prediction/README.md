# Customer Churn Prediction

Predicts whether a telecom customer will churn using account, billing, and
service-usage features. Compares a Logistic Regression baseline against a
Random Forest classifier.

## Overview

Customer churn is one of the most common applied ML problems in telecom/SaaS
businesses — this project builds an end-to-end pipeline: synthetic dataset
generation → preprocessing → model training → evaluation → interpretation.

## Tech Stack

- **Python**, **Pandas**, **NumPy** — data handling
- **Scikit-learn** — Logistic Regression, Random Forest, train/test split, metrics
- **Matplotlib**, **Seaborn** — visualization

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.838 | 0.766 | 0.725 | 0.745 | 0.912 |
| Random Forest | 0.835 | 0.778 | 0.695 | 0.734 | 0.896 |

*(exact numbers are saved fresh to `results.json` each run)*

### Visualizations

- `images/confusion_matrix.png` — Random Forest confusion matrix
- `images/roc_curve.png` — ROC curve comparison between both models
- `images/feature_importance.png` — top 10 features driving churn

Top churn drivers: contract type (month-to-month customers churn far more),
number of support calls, and tenure.

## Project Structure

```
customer-churn-prediction/
├── data/
│   └── telecom_churn.csv        # generated dataset
├── src/
│   ├── generate_data.py         # synthetic dataset generator
│   └── train_model.py           # preprocessing, training, evaluation
├── images/                      # output plots
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python src/generate_data.py    # generates data/telecom_churn.csv
python src/train_model.py      # trains models, saves plots + results.json
```

## What This Demonstrates

- Feature engineering with categorical encoding (one-hot)
- Baseline vs. ensemble model comparison
- Standard classification metrics (accuracy, precision, recall, F1, ROC-AUC)
- Model interpretability via feature importance

## Possible Extensions

- Hyperparameter tuning with `GridSearchCV`
- SHAP values for per-prediction explainability
- Deploy as a Flask/FastAPI scoring endpoint
