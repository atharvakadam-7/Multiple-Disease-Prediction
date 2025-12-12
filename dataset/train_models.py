import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# Load datasets
diabetes_df = pd.read_csv('diabetes.csv')
heart_df = pd.read_csv('heart.csv')
parkinsons_df = pd.read_csv('parkinsons.csv')

# Diabetes Model (using Random Forest)
X_diabetes = diabetes_df.drop(columns='Outcome', axis=1)
y_diabetes = diabetes_df['Outcome']
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_diabetes, y_diabetes, test_size=0.2, stratify=y_diabetes)
scaler_d = StandardScaler()
X_train_d = scaler_d.fit_transform(X_train_d)
model_diabetes = RandomForestClassifier()
model_diabetes.fit(X_train_d, y_train_d)
joblib.dump(model_diabetes, 'diabetes_model.sav')
joblib.dump(scaler_d, 'diabetes_scaler.sav')

# Heart Disease Model (Logistic Regression)
X_heart = heart_df.drop(columns='target', axis=1)
y_heart = heart_df['target']
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_heart, y_heart, test_size=0.2, stratify=y_heart)
scaler_h = StandardScaler()
X_train_h = scaler_h.fit_transform(X_train_h)
model_heart = LogisticRegression()
model_heart.fit(X_train_h, y_train_h)
joblib.dump(model_heart, 'heart_disease_model.sav')
joblib.dump(scaler_h, 'heart_scaler.sav')

# Parkinson's Disease Model (Logistic Regression)
X_parkinsons = parkinsons_df.drop(columns=['name', 'status'], axis=1)
y_parkinsons = parkinsons_df['status']
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_parkinsons, y_parkinsons, test_size=0.2, stratify=y_parkinsons)
scaler_p = StandardScaler()
X_train_p = scaler_p.fit_transform(X_train_p)
model_parkinsons = LogisticRegression()
model_parkinsons.fit(X_train_p, y_train_p)
joblib.dump(model_parkinsons, 'parkinsons_model.sav')
joblib.dump(scaler_p, 'parkinsons_scaler.sav')

print("All models trained and saved successfully!")
