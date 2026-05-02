# Multiple Disease Prediction System

A machine learning web application that predicts the likelihood of three conditions — Diabetes, Heart Disease, and Parkinson's Disease — based on health metrics entered by the user. Each disease has its own trained model, and the whole thing runs as a Streamlit app so there's no setup beyond installing the dependencies.

---

## How It Works

The app loads three pre-trained Scikit-Learn models from the `saved_models/` directory at startup. When a user fills in the input form for a given disease and submits it, the inputs are passed directly to the corresponding model and the prediction comes back instantly. No API calls, no database — just the serialized model doing its job.

The three prediction modules are independent of each other. You can use one without touching the others.

---

## Models

| Disease | Key Input Features | Training Dataset |
|---|---|---|
| Diabetes | Glucose, BMI, insulin, age, pregnancies | Pima Indians Diabetes dataset |
| Heart Disease | Chest pain type, cholesterol, resting BP, max heart rate | Cleveland Heart Disease dataset |
| Parkinson's | MDVP voice frequency and amplitude measures | UCI Parkinson's dataset |

The original training notebooks are in `colab_files/` if you want to see how the models were built, inspect the EDA, or retrain on updated data.

---

## Tech Stack

- **Streamlit** — web interface and user inputs
- **Scikit-Learn** — model training and inference
- **NumPy** — input preprocessing
- **Pickle** — model serialization and loading at runtime

---

## Repository Structure

```
Multiple-Disease-Prediction/
│
├── app.py                      # Main Streamlit application
│
├── saved_models/               # Pre-trained .sav model files
│   ├── diabetes_model.sav
│   ├── heart_disease_model.sav
│   └── parkinsons_model.sav
│
├── dataset/                    # Original CSV files used for training
│
├── colab_files/                # Notebooks for EDA and model training
│
└── requirements.txt
```

---

## Getting Started

**1. Clone the repo**

```bash
git clone https://github.com/atharvakadam-7/Multiple-Disease-Prediction.git
cd Multiple-Disease-Prediction
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the app**

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. Use the sidebar to switch between the three disease prediction pages.

---

## Notes

The `.sav` model files are already included in `saved_models/`, so you don't need to retrain anything to get the app running out of the box.

The models were trained on standard publicly available medical datasets for learning and demonstration purposes. The predictions this app produces are not a substitute for clinical diagnosis and shouldn't be used to make actual medical decisions.

If you want to experiment with the models — swap in a different algorithm, tune hyperparameters, or test on new data — the Jupyter notebooks in `colab_files/` walk through the full training pipeline including data cleaning, feature selection, and model evaluation.
