# 1. Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import pickle
import os

# 2. Load the dataset
df = pd.read_csv(r"C:\Users\ATHARV\Downloads\multiple-disease-prediction-streamlit-app-main\multiple-disease-prediction-streamlit-app-main\dataset\parkinsons_symptom_dataset")  # adjust path if needed

# 3. Select the 5 relevant features
selected_features = ['Tremors', 'Muscle_Stiffness', 'Balance_Problems', 'Handwriting_Changes', 'Speech_Changes']
X = df[selected_features]
y = df['Parkinsons_Diagnosis']  # make sure 'status' is your target column

# 4. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Create a pipeline with StandardScaler and SVM
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(probability=True, kernel='linear'))
])

# 6. Train the model
pipeline.fit(X_train, y_train)

# 7. Save the trained model
os.makedirs("saved_models", exist_ok=True)
with open("saved_models/parkinsons_symptom_model_5features.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model trained and saved successfully!")
