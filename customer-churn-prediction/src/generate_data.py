"""
Generates a synthetic telecom customer churn dataset with realistic,
correlated feature patterns (not pure random noise) so the downstream
model actually has signal to learn from.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

df = pd.DataFrame({
    "customer_id": [f"CUST{i:05d}" for i in range(N)],
    "tenure_months": np.random.randint(0, 72, N),
    "monthly_charges": np.round(np.random.uniform(18, 120, N), 2),
    "contract_type": np.random.choice(
        ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20]
    ),
    "internet_service": np.random.choice(
        ["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.20]
    ),
    "tech_support": np.random.choice(["Yes", "No"], N, p=[0.4, 0.6]),
    "payment_method": np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N
    ),
    "num_support_calls": np.random.poisson(1.5, N),
})

df["total_charges"] = np.round(df["monthly_charges"] * df["tenure_months"] + np.random.normal(0, 50, N), 2)
df["total_charges"] = df["total_charges"].clip(lower=0)

# Build churn probability from real-ish drivers, then sample a label.
churn_logit = (
    -1.2
    + 1.4 * (df["contract_type"] == "Month-to-month")
    - 0.9 * (df["contract_type"] == "Two year")
    + 0.6 * (df["internet_service"] == "Fiber optic")
    - 0.5 * (df["tech_support"] == "Yes")
    + 0.35 * df["num_support_calls"]
    - 0.02 * df["tenure_months"]
    + 0.01 * (df["monthly_charges"] - 60) / 10
    + np.random.normal(0, 0.6, N)
)
churn_prob = 1 / (1 + np.exp(-churn_logit))
df["churned"] = (churn_prob > 0.5).astype(int)

df.to_csv("/home/claude/customer-churn-prediction/data/telecom_churn.csv", index=False)
print(f"Generated {len(df)} rows. Churn rate: {df['churned'].mean():.2%}")
