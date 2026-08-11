"""
Customer Churn Prediction
--------------------------
Loads the telecom dataset, preprocesses it, trains a Logistic Regression
baseline and a Random Forest model, compares them, and saves evaluation
plots + the trained model.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)
import joblib
import json
import os

DATA_PATH = "data/telecom_churn.csv"
IMG_DIR = "images"
os.makedirs(IMG_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# ---- Preprocessing ----
X = df.drop(columns=["customer_id", "churned"])
y = df["churned"]

X = pd.get_dummies(X, columns=[
    "contract_type", "internet_service", "tech_support", "payment_method"
], drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---- Models ----
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
rf.fit(X_train, y_train)

results = {}
for name, model, X_te in [
    ("Logistic Regression", log_reg, X_test_scaled),
    ("Random Forest", rf, X_test),
]:
    preds = model.predict(X_te)
    probs = model.predict_proba(X_te)[:, 1]
    results[name] = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
        "roc_auc": round(roc_auc_score(y_test, probs), 4),
    }

print(json.dumps(results, indent=2))
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

# ---- Confusion matrix (Random Forest) ----
rf_preds = rf.predict(X_test)
cm = confusion_matrix(y_test, rf_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
plt.title("Random Forest — Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/confusion_matrix.png", dpi=120)
plt.close()

# ---- ROC curves ----
plt.figure(figsize=(6, 5))
for name, model, X_te in [
    ("Logistic Regression", log_reg, X_test_scaled),
    ("Random Forest", rf, X_test),
]:
    probs = model.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/roc_curve.png", dpi=120)
plt.close()

# ---- Feature importance (Random Forest) ----
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(7, 5))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/feature_importance.png", dpi=120)
plt.close()

joblib.dump(rf, "churn_model_rf.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nSaved: results.json, images/*.png, churn_model_rf.pkl")
