import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Load the dataset
df = pd.read_csv("parkinsons_symptom_dataset.csv")

# Rename label column if needed
if "Parkinsons_Diagnosis" in df.columns:
    df.rename(columns={"Parkinsons_Diagnosis": "target"}, inplace=True)

# Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# Initialize a LabelEncoder
label_encoder = LabelEncoder()

# Encode all categorical columns (if any)
for column in X.columns:
    if X[column].dtype == 'object':  # Check if the column is categorical (i.e., string type)
        X[column] = label_encoder.fit_transform(X[column])

# Train the model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Ensure the save directory exists
os.makedirs("saved_models", exist_ok=True)

# Save the model
joblib.dump(model, "saved_models/parkinsons_symptom_model.pkl")

print("✅ Model trained and saved to 'saved_models/parkinsons_symptom_model.pkl'")
