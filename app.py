import joblib
import numpy as np
import pandas as pd
import streamlit as st

model = joblib.load("model.joblib")

st.title("Heart Disease Predictor")
st.write(
    "Enter a patient's clinical measurements. The model (SVM, trained on the UCI Heart Disease "
    "dataset of 920 patients) predicts whether the patient has heart disease. "
    "This is a student project, not medical advice."
)

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", min_value=20, max_value=100, value=55)
    sex = st.selectbox("Sex", ["Male", "Female"])
    cp = st.selectbox("Chest pain type", ["asymptomatic", "atypical angina", "non-anginal", "typical angina"])
    trestbps = st.number_input("Resting blood pressure (mm Hg, 0 = not measured)", min_value=0, max_value=250, value=130)
    chol = st.number_input("Cholesterol (mg/dl, 0 = not measured)", min_value=0, max_value=650, value=240)
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", ["No", "Yes"])
with col2:
    restecg = st.selectbox("Resting ECG", ["normal", "st-t abnormality", "lv hypertrophy", "Unknown"])
    thalch = st.number_input("Maximum heart rate (bpm)", min_value=60, max_value=220, value=150)
    exang = st.selectbox("Exercise-induced angina", ["No", "Yes"])
    oldpeak = st.slider("ST depression (oldpeak)", min_value=0.0, max_value=6.0, value=1.0, step=0.1)
    slope = st.selectbox("ST slope", ["upsloping", "flat", "downsloping", "Unknown"])

if st.button("Predict"):
    row = {
        "age": age,
        "sex": 1 if sex == "Male" else 0,
        "cp": cp,
        # 0 means "not measured" in the dataset, so it is treated as missing (as in training)
        "trestbps": np.nan if trestbps == 0 else float(trestbps),
        "chol": np.nan if chol == 0 else float(chol),
        "fbs": 1 if fbs == "Yes" else 0,
        "restecg": restecg,
        "thalch": thalch,
        "exang": 1 if exang == "Yes" else 0,
        "oldpeak": oldpeak,
        "slope": slope,
        "HR_reserve": (220 - age) - thalch,
    }
    X = pd.DataFrame([row])
    pred = int(model.predict(X)[0])
    if pred == 1:
        st.error("Prediction: heart disease")
    else:
        st.success("Prediction: no heart disease")
    st.caption("Model: SVM (RBF kernel), test accuracy 0.793 on 184 held-out patients.")
