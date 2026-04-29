from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.utils import resample
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier   # ✅ CHANGED

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
# GLOBAL — Train model once when server starts
# ─────────────────────────────────────────────────────────────
print("Loading and training model...")

df = pd.read_excel("student dropout prediction.xlsx")
df.columns = df.columns.str.strip()

df["Target"] = df["Target"].replace({
    "Graduate": "Non-Dropout",
    "Enrolled": "Non-Dropout"
})

# Balance dataset
majority = df[df["Target"] == "Non-Dropout"]
minority = df[df["Target"] == "Dropout"]

minority_up = resample(minority, replace=True,
                       n_samples=len(majority), random_state=42)

df_bal = pd.concat([majority, minority_up]).sample(
    frac=1, random_state=42).reset_index(drop=True)

X = df_bal.drop("Target", axis=1)
y = (df_bal["Target"] == "Dropout").astype(int)

# Scaling
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Feature Selection (RFE)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_rfe = LogisticRegression(max_iter=1000, random_state=42)

feat_scores = np.zeros(X_scaled.shape[1])

for tr, val in skf.split(X_scaled, y):
    rfe = RFE(estimator=lr_rfe, n_features_to_select=20, step=1)
    rfe.fit(X_scaled.iloc[tr], y.iloc[tr])
    feat_scores += rfe.ranking_

feat_scores /= 5

selected_features = X_scaled.columns[
    feat_scores <= feat_scores.mean()].tolist()

X_sel = X_scaled[selected_features]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_sel, y, test_size=0.2, random_state=42, stratify=y)

# ─────────────────────────────────────────────────────────────
# ✅ XGBOOST MODEL
# ─────────────────────────────────────────────────────────────
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

ALL_FEATURES = list(X.columns)

print(f"Model ready! Selected features: {len(selected_features)}")


# ─────────────────────────────────────────────────────────────
# ROUTE 1 — Home Page
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
                           features=selected_features)


# ─────────────────────────────────────────────────────────────
# ROUTE 2 — Predict
# ─────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        student = {col: 0 for col in ALL_FEATURES}
        for key, val in data.items():
            if key in student:
                student[key] = float(val)

        student_df = pd.DataFrame([student])

        student_scaled = pd.DataFrame(
            scaler.transform(student_df), columns=ALL_FEATURES)

        student_sel = student_scaled[selected_features]

        # ✅ XGBoost prediction
        prob = float(model.predict_proba(student_sel)[0][1])
        prediction = int(prob >= 0.5)

        prob_pct = round(prob * 100, 2)
        safe_pct = round((1 - prob) * 100, 2)

        if prediction == 1:
            risk = "HIGH" if prob > 0.70 else "MEDIUM"
            label = "DROPOUT"
            action = ("Immediate intervention required! "
                      "Contact student and provide support.")
        else:
            risk = "SAFE"
            label = "NON-DROPOUT"
            action = "Student is performing well. Regular monitoring advised."

        return jsonify({
            "success": True,
            "prediction": label,
            "probability": prob_pct,
            "safe_prob": safe_pct,
            "risk": risk,
            "action": action,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


# ─────────────────────────────────────────────────────────────
# ROUTE 3 — Features
# ─────────────────────────────────────────────────────────────
@app.route("/features")
def features():
    return jsonify({"features": selected_features})


if __name__ == "__main__":
    app.run(debug=True, port=5000)