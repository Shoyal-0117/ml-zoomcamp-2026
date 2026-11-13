# Diabetes Risk Prediction

A machine learning web service that predicts whether a patient is at risk of diabetes based on clinical diagnostic measurements.

Built as part of the [ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp) midterm project.

---

## Problem Statement

Diabetes is a chronic condition affecting millions worldwide. Early detection significantly improves patient outcomes and reduces long-term healthcare costs.

This project trains a binary classifier on the **Pima Indians Diabetes Dataset** to predict diabetes risk from 8 clinical features. The final model is served as a REST API — a health application or clinician tool can send patient data as JSON and receive an instant risk prediction.

---

## Dataset

**Source:** [Pima Indians Diabetes Dataset — Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

- 768 patients, 8 features, 1 binary target (`Outcome`: 0 = No Diabetes, 1 = Diabetes)
- Class balance: 65% negative, 35% positive

**Features:**

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (2hr oral glucose tolerance test) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function (genetic risk score) |
| Age | Age in years |

> **Note:** Zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are biologically impossible and were treated as missing — replaced with column medians during preprocessing.

---

## EDA Summary

- Glucose and BMI are the strongest predictors of diabetes
- Insulin and SkinThickness had the highest zero (missing) rates (~49% and ~30%)
- Mild class imbalance (65/35) — handled via stratified splits
- No duplicate rows; all features are numeric

---

## Modeling

Three models were trained and evaluated using AUC-ROC on a validation set:

| Model | Val AUC |
|---|---|
| Logistic Regression | baseline |
| Decision Tree (tuned max_depth) | mid |
| **Random Forest ✅** | **best** |

**Best model:** Random Forest  
**Hyperparameters:** `n_estimators=100`, `max_depth=5`, `random_state=42`  
**Test AUC:** 0.7922  
**Test Accuracy:** 0.7208

---

## Project Structure

```
midterm-project/
├── notebook.ipynb       # EDA, model training, evaluation
├── train.py             # Trains final model → saves model.bin
├── predict.py           # Loads model → Flask REST API
├── Dockerfile           # Container definition
├── Pipfile              # Dependencies (pipenv)
├── Pipfile.lock
├── data/
│   └── diabetes.csv     # Dataset
└── README.md
```

---

## How to Run Locally

### Option 1 — Python directly

```bash
# 1. Clone the repo
git clone https://github.com/Shoyal-0117/ml-zoomcamp-2026
cd ml-zoomcamp-2026/midterm-project

# 2. Install dependencies
pip install pipenv
pipenv install

# 3. Train the model
pipenv run python train.py

# 4. Start the API
pipenv run python predict.py
```

### Option 2 — Docker (recommended)

```bash
# 1. Build the image
docker build -t diabetes-risk-prediction .

# 2. Run the container
docker run -it --rm -p 9696:9696 diabetes-risk-prediction
```

---

## API Usage

### Predict endpoint

**POST** `/predict`

**Request:**
```bash
curl -X POST http://localhost:9696/predict \
     -H "Content-Type: application/json" \
     -d '{
           "Pregnancies": 8,
           "Glucose": 183,
           "BloodPressure": 64,
           "SkinThickness": 0,
           "Insulin": 0,
           "BMI": 23.3,
           "DiabetesPedigreeFunction": 0.672,
           "Age": 32
         }'
```

**Response:**
```json
{
  "diabetes_probability": 0.6569,
  "diabetes_risk": "high",
  "prediction": 1
}
```

### Health check

**GET** `/health`

```bash
curl http://localhost:9696/health
# {"status": "ok"}
```

---

## Cloud Deployment

The service is deployed on **Render** and publicly accessible at:

```
https://diabetes-risk-prediction-vp95.onrender.com/predict
```

> Note: Free tier spins down after inactivity. First request may take ~30 seconds to wake up.

---


> Note: Free tier spins down after inactivity. First request may take ~30 seconds to wake up.

**Test the live API:**

```bash
curl -X POST https://diabetes-risk-prediction-vp95.onrender.com/predict \
     -H "Content-Type: application/json" \
     -d '{
           "Pregnancies": 8,
           "Glucose": 183,
           "BloodPressure": 64,
           "SkinThickness": 0,
           "Insulin": 0,
           "BMI": 23.3,
           "DiabetesPedigreeFunction": 0.672,
           "Age": 32
         }'
```

**Expected response:**

```json
{
  "diabetes_probability": 0.6569,
  "diabetes_risk": "high",
  "prediction": 1
}
```

## Dependencies

Managed with `pipenv`. Key packages:

| Package | Version |
|---|---|
| Python | 3.11 |
| flask | 3.1.3 |
| scikit-learn | 1.9.1 |
| numpy | (latest compatible) |

---

## Evaluation Criteria Coverage

| Criterion | Status |
|---|---|
| Problem description | ✅ |
| EDA | ✅ Extensive (distributions, correlations, missing value analysis) |
| Model training & tuning | ✅ 3 models, hyperparameter tuning |
| Reproducibility | ✅ Dataset included, scripts tested from fresh clone |
| Model deployment (Flask) | ✅ |
| Dependency management (Pipenv) | ✅ |
| Containerization (Docker) | ✅ |
| Cloud deployment (Render) | ✅ |
