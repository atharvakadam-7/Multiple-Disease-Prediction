import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv(r"C:\Users\ATHARV\Downloads\multiple-disease-prediction-streamlit-app-main\multiple-disease-prediction-streamlit-app-main\dataset\parkinsons_symptom_dataset.csv")

# Encode categorical columns using LabelEncoder (or manually like in your example)
label_encoder = LabelEncoder()
df['Tremors'] = label_encoder.fit_transform(df['Tremors'])
df['Muscle_Stiffness'] = label_encoder.fit_transform(df['Muscle_Stiffness'])
df['Balance_Problems'] = label_encoder.fit_transform(df['Balance_Problems'])
df['Handwriting_Changes'] = label_encoder.fit_transform(df['Handwriting_Changes'])
df['Speech_Changes'] = label_encoder.fit_transform(df['Speech_Changes'])

# Encode the target column (Parkinson's diagnosis)
df['Parkinsons_Diagnosis'] = label_encoder.fit_transform(df['Parkinsons_Diagnosis'])

# Define the features (X) and target (y)
X = df[['Tremors', 'Muscle_Stiffness', 'Balance_Problems', 'Handwriting_Changes', 'Speech_Changes']]
y = df['Parkinsons_Diagnosis']

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the SVM model
svm_model = SVC(probability=True)

# Train the model on the training data
svm_model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = svm_model.predict(X_test)

# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the model and encoder to a file using pickle
with open('parkinsons_svm_model_with_encoder.sav', 'wb') as f:
    pickle.dump((svm_model, label_encoder), f)

print("Model and encoder saved successfully!")
