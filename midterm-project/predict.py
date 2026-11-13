import pickle
import numpy as np
from flask import Flask, request, jsonify

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_FILE = 'model.bin'

# Same imputation values as training — median from the full dataset
# These are fixed constants so the API is stateless
MEDIAN_IMPUTE = {
    'Glucose':       117.0,
    'BloodPressure':  72.0,
    'SkinThickness':  23.0,
    'Insulin':        30.5,
    'BMI':            32.0,
}

# ── Load Model ─────────────────────────────────────────────────────────────────
with open(MODEL_FILE, 'rb') as f_in:
    feature_columns, model = pickle.load(f_in)

print(f"Model loaded. Features: {feature_columns}")

# ── Flask App ──────────────────────────────────────────────────────────────────
app = Flask('diabetes-risk-prediction')


def preprocess(patient: dict) -> np.ndarray:
    """Apply same preprocessing as training: impute zeros, enforce column order."""
    for col, median_val in MEDIAN_IMPUTE.items():
        if col in patient and (patient[col] == 0 or patient[col] is None):
            patient[col] = median_val

    # Enforce exact column order the model was trained on
    row = [patient.get(col, 0) for col in feature_columns]
    return np.array([row])


@app.route('/predict', methods=['POST'])
def predict():
    patient = request.get_json()

    if not patient:
        return jsonify({'error': 'No input data provided'}), 400

    X = preprocess(patient)

    prob      = float(model.predict_proba(X)[0, 1])
    diabetic  = prob >= 0.5

    result = {
        'diabetes_probability': round(prob, 4),
        'diabetes_risk':        'high' if diabetic else 'low',
        'prediction':           int(diabetic)
    }
    return jsonify(result)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=9696)
