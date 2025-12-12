# Multiple Disease Prediction System 🏥

A machine learning web application capable of predicting multiple diseases (Diabetes, Heart Disease, Parkinson's) based on user health metrics. Built with **Flask** and **Scikit-Learn**.

## 🚀 Features
- **Multiple Models**: Predicts Diabetes, Heart Disease, and Parkinson's using separate trained models.
- **Web Interface**: Simple input forms for users to enter medical details.
- **Real-time Prediction**: Instant results using pre-trained `.sav` models.

## 🛠️ Tech Stack
- **Backend**: Flask (Python)
- **ML Libraries**: Scikit-Learn, NumPy, Pickle
- **Frontend**: HTML/CSS (Jinja2 templates)

## 📂 Project Structure
- `app.py`: Main application logic.
- `saved_models/`: Serialized ML models trained on medical datasets.
- `dataset/`: Original CSV data used for training.
- `colab_files.../`: Notebooks used for EDA and model training.

## 💻 How to Run
1. Clone the repo:
git clone https://github.com/atharvakadam-7/Multiple-Disease-Prediction.git
2. Install requirements:
pip install -r requirements.txt
3. Run the app:
streamlit run app.py
