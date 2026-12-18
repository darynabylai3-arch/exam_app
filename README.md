# Heart Disease Predictor

A small web app that predicts whether a patient has heart disease from routine clinical measurements.
It is the final deployment of the **Team 16 (Jigaz)** machine learning course project.

**Live demo:** https://heart-risk-svm-meteorit.streamlit.app/
(opens without login; free apps sleep when unused, so the first load can take a few seconds)

> This is a student project for learning purposes. It is **not** medical advice and must not be used to diagnose anyone.

---

## What the app does

1. You enter 11 clinical values (age, sex, chest pain type, blood pressure, cholesterol, fasting blood sugar,
   resting ECG, maximum heart rate, exercise-induced angina, ST depression, ST slope).
2. You press **Predict**.
3. The saved model returns **"heart disease"** or **"no heart disease"**.

The model is loaded once from `model.joblib` (a full scikit-learn `Pipeline` with preprocessing), so the app
never retrains and accepts raw input values.

Two quick examples to try:

| | Age | Sex | Chest pain | Max HR | Exercise angina | ST depression | ST slope | Cholesterol | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 35 | Female | atypical angina | 185 | No | 0.0 | upsloping | 190 | no heart disease |
| 2 | 63 | Male | asymptomatic | 110 | Yes | 2.5 | flat | 240 | heart disease |

(All other fields at their defaults.)

---

## The project

**Problem.** Binary classification: does a patient have heart disease (`num > 0`) or not?

**Data.** UCI Heart Disease dataset, 920 patients from four clinical sources (Cleveland, Hungary, Switzerland,
VA Long Beach). 509 patients (55.3%) have heart disease, 411 (44.7%) do not.
Source: Janosi, Steinbrunn, Pfisterer and Detrano (1988), [UCI Machine Learning Repository](https://doi.org/10.24432/C52P4X).

**Features (11 + 1 engineered).** age, sex, chest pain type (`cp`), resting blood pressure (`trestbps`),
cholesterol (`chol`), fasting blood sugar (`fbs`), resting ECG (`restecg`), maximum heart rate (`thalch`),
exercise-induced angina (`exang`), ST depression (`oldpeak`), ST slope (`slope`), and
`HR_reserve = (220 - age) - thalch`.

**Preprocessing.** Zeros in cholesterol and resting blood pressure are physiologically impossible, so they are
treated as missing. Numeric features: median imputation + standard scaling. Binary features: most frequent
value. Nominal features: one-hot encoding with an `Unknown` category. Everything is inside one `Pipeline`,
so imputation and scaling are learned from training data only (no leakage).

**Evaluation.** Stratified 80/20 split (`random_state=42`: 736 train, 184 test) and 5-fold stratified
cross-validation on the training set. No hyperparameters were tuned (defaults, `k=5` for KNN, RBF kernel for SVM).

| Model | CV accuracy | Test accuracy | CV F1 | Test F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.792 ± 0.026 | 0.804 | 0.816 ± 0.018 | 0.829 |
| K-Nearest Neighbors (k = 5) | 0.785 ± 0.025 | 0.810 | 0.815 ± 0.014 | 0.840 |
| Decision Tree | 0.717 ± 0.056 | 0.712 | 0.748 ± 0.037 | 0.746 |
| **SVM (RBF kernel), used in the app** | **0.804 ± 0.027** | 0.793 | **0.834 ± 0.016** | 0.829 |

**Result.** The SVM has the best cross-validated F1, but its margin over the baseline is within one standard
deviation, and on the 184-patient test set the differences between the top three models are within noise.
We chose the SVM on cross-validation, because one small test set cannot rank models reliably.

**Error analysis (SVM, test set).** 92 sick patients correctly flagged, 54 healthy correctly cleared,
28 false positives, 10 false negatives. Half of the false positives (14 of 28) have asymptomatic chest pain:
the model flags 14 of the 18 healthy patients in that group, because most patients with asymptomatic chest
pain really are sick.

**Hypothesis.** ST slope, chest pain type and ST depression carry more signal than age and cholesterol.
Removing those three features lowered CV F1 by 0.034 to 0.070; removing age and cholesterol changed CV F1 by
at most 0.017.

**Limitations.** Small dataset, no hyperparameter tuning, and 22% of cholesterol values are missing and
imputed with a single median.

---

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit app (inputs, Predict button, result) |
| `model.joblib` | Saved SVM pipeline (preprocessing + classifier) |
| `requirements.txt` | Pinned library versions (the same ones used to train the model) |
| `train_model.py` | Script that trains and saves `model.joblib` (needs `heart_disease_uci.csv` from the UCI dataset) |
| `.streamlit/config.toml` | Hides the default Deploy button |

## Run it locally

```bash
git clone https://github.com/darynabylai3-arch/exam_app.git
cd exam_app
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

To retrain the model, download the UCI Heart Disease data as `heart_disease_uci.csv` into the same folder and run
`python train_model.py`.

## Built with

[Streamlit](https://streamlit.io/) · [scikit-learn](https://scikit-learn.org/) · [pandas](https://pandas.pydata.org/) ·
[joblib](https://joblib.readthedocs.io/) · deployed on [Streamlit Community Cloud](https://streamlit.io/cloud)

## Contact

Telegram: [@meteoritnah](https://t.me/meteoritnah)
