import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = 'data/diabetes.csv'
OUTPUT_FILE = 'model.bin'
SEED        = 42

# Best hyperparameters found during notebook tuning — update if yours differ
BEST_N_ESTIMATORS = 100   
BEST_MAX_DEPTH    = 5     

# Columns where 0 is biologically impossible → replace with median
ZERO_NOT_VALID = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# ── Data Loading ───────────────────────────────────────────────────────────────
print(f"Loading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)

# ── Preprocessing ──────────────────────────────────────────────────────────────
for col in ZERO_NOT_VALID:
    median_val = df[col].replace(0, np.nan).median()
    df[col] = df[col].replace(0, median_val)

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 80/20 split — use ALL non-test data for final training (no val split needed here)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ── Model Training ─────────────────────────────────────────────────────────────
print(f"\nTraining Random Forest (n_estimators={BEST_N_ESTIMATORS}, max_depth={BEST_MAX_DEPTH})...")

model = RandomForestClassifier(
    n_estimators=BEST_N_ESTIMATORS,
    max_depth=BEST_MAX_DEPTH,
    random_state=SEED,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ── Evaluation ─────────────────────────────────────────────────────────────────
y_pred = model.predict_proba(X_test)[:, 1]
auc    = roc_auc_score(y_test, y_pred)
print(f"Test AUC: {auc:.4f}")

# ── Save Model ─────────────────────────────────────────────────────────────────
# Saving: (feature_columns, model) so predict.py knows exact column order
with open(OUTPUT_FILE, 'wb') as f_out:
    pickle.dump((list(X.columns), model), f_out)

print(f"\nModel saved to → {OUTPUT_FILE}")
