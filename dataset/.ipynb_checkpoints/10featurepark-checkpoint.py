import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import pickle

# Load the dataset
df = pd.read_csv(r'C:\Users\ATHARV\Downloads\multiple-disease-prediction-streamlit-app-main\multiple-disease-prediction-streamlit-app-main\saved_models\parkinsons.csv')

# Define selected features and target
selected_features = [
    'MDVP:Fo(Hz)',
    'MDVP:Fhi(Hz)',
    'MDVP:Flo(Hz)',
    'MDVP:Jitter(%)',
    'MDVP:Jitter(Abs)',
    'MDVP:RAP',
    'MDVP:PPQ',
    'Jitter:DDP',
    'MDVP:Shimmer',
    'MDVP:Shimmer(dB)'
]
X = df[selected_features]
y = df['status']

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = SVC(probability=True)
model.fit(X_train, y_train)

# Save the trained model
with open('saved_models/parkinsons_model_10features.pkl', 'wb') as f:
    pickle.dump(model, f)
