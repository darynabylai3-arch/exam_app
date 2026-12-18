"""Train the project's final model (SVM, RBF) on the same 80% training split used in the report and save it.
The saved object is a full scikit-learn Pipeline, so the app can pass raw inputs."""
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC

RANDOM_STATE = 42
raw = pd.read_csv('heart_disease_uci.csv')
df = raw[['age','sex','cp','trestbps','chol','fbs','restecg','thalch','exang','oldpeak','slope','num']].copy()
df['target'] = (df['num'] > 0).astype(int)
df['chol'] = df['chol'].replace(0, np.nan)
df['trestbps'] = df['trestbps'].replace(0, np.nan)
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})
df['exang'] = df['exang'].map({True: 1, False: 0, 'True': 1, 'False': 0})
df['fbs'] = df['fbs'].map({True: 1, False: 0, 'True': 1, 'False': 0})
for c in ['restecg', 'slope', 'cp']:
    df[c] = df[c].fillna('Unknown')
df['HR_reserve'] = (220 - df['age']) - df['thalch']
X = df.drop(columns=['num', 'target']); y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

NUM = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'HR_reserve']
BIN = ['sex', 'exang', 'fbs']
CAT = ['cp', 'restecg', 'slope']
pre = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), NUM),
    ('bin', SimpleImputer(strategy='most_frequent'), BIN),
    ('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
])
model = Pipeline([('pre', pre), ('clf', SVC(kernel='rbf', random_state=RANDOM_STATE))]).fit(X_train, y_train)
joblib.dump(model, 'model.joblib')
print('saved model.joblib; test accuracy on held-out split:', round(model.score(X_test, y_test), 3))
print('categories:', {c: sorted(X[c].dropna().unique().tolist()) for c in CAT})
