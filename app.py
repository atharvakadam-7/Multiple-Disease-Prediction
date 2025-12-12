import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Load models
diabetes_model = pickle.load(open('saved_models/diabetes_model_with_proba.sav', 'rb'))
heart_disease_model = pickle.load(open('saved_models/heart_model_with_proba.sav', 'rb'))
parkinsons_model = pickle.load(open('saved_models/parkinsons_model_10features.pkl', 'rb'))
parkinsons_symptom_model = joblib.load("saved_models/parkinsons_symptom_model.pkl")


# Page config
st.set_page_config(page_title="Multi-Disease Prediction App", layout="wide")
st.markdown("<h1 style='text-align: center;'>🩺 Multiple Disease Prediction App</h1>", unsafe_allow_html=True)
st.markdown("---")

# Sidebar navigation
st.sidebar.title("Choose Prediction Type")
selected = st.sidebar.radio(
    "Go to",
    (
        "Diabetes Prediction using Clinical Reports",
        "Diabetes Prediction using Symptoms",
        "Heart Disease Prediction using Clinical Reports",
        "Heart Disease Prediction using Symptoms",
        "Parkinson's Disease Prediction using Clinical Reports",
        "Parkinson's Disease Prediction using Symptoms"
    )
)

# Utility function for bar chart
def show_input_vs_average_chart(user_values, feature_names, dataset_path, title):
    df = pd.read_csv(dataset_path)
    avg_values = df[feature_names].mean().tolist()

    x = np.arange(len(feature_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, user_values, width, label='Your Input', color='skyblue')
    bars2 = ax.bar(x + width/2, avg_values, width, label='Average (Dataset)', color='orange')

    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, rotation=45, ha='right')
    ax.legend()
    plt.tight_layout()

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    st.markdown("### 🔍 Input Comparison")
    st.pyplot(fig)

# Diabetes - Clinical Reports
if selected == "Diabetes Prediction using Clinical Reports":
    st.header("🧪 Diabetes Prediction from Clinical Reports")

    col1, col2, col3 = st.columns(3)
    with col1:
        Pregnancies = st.number_input("Pregnancies", min_value=0)
        SkinThickness = st.number_input("Skin Thickness", min_value=0)
        Age = st.number_input("Age", min_value=1)
    with col2:
        Glucose = st.number_input("Glucose Level", min_value=0)
        Insulin = st.number_input("Insulin Level", min_value=0)
    with col3:
        BloodPressure = st.number_input("Blood Pressure", min_value=0)
        BMI = st.number_input("BMI", min_value=0.0)
        DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0)

    if st.button("Predict Diabetes"):
        input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
                                BMI, DiabetesPedigreeFunction, Age]])
        prob = diabetes_model.predict_proba(input_data)[0][1]
        st.success(f"🩸 Probability of Diabetes: {prob*100:.2f}%")

        if prob > 0.5:
            st.warning("You might be at risk of Diabetes. Consider a medical check-up.")
        else:
            st.info("You seem to be at low risk. Maintain a healthy lifestyle!")

        user_values = [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
                       BMI, DiabetesPedigreeFunction, Age]
        feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                         'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        show_input_vs_average_chart(user_values, feature_names, "saved_models/diabetes.csv", "Diabetes Input vs Dataset Average")

# Diabetes - Symptoms
elif selected == "Diabetes Prediction using Symptoms":
    st.header("🧪 Diabetes Prediction from Symptoms")
    options = ["No", "Sometimes", "Yes"]

    polyuria = st.selectbox("Do you urinate frequently?", options)
    polydipsia = st.selectbox("Do you feel excessively thirsty?", options)
    fatigue = st.selectbox("Do you often feel tired or weak?", options)
    blurred_vision = st.selectbox("Do you experience blurred vision?", options)
    slow_healing = st.selectbox("Do your wounds take long to heal?", options)

    symptoms = [polyuria, polydipsia, fatigue, blurred_vision, slow_healing]
    symptom_score = sum(["No", "Sometimes", "Yes"].index(s)/2 for s in symptoms)

    if st.button("Estimate Diabetes Risk"):
        prob = symptom_score / len(symptoms)
        st.success(f"🩸 Estimated Probability of Diabetes: {prob*100:.2f}%")
        user_values = [("No", "Sometimes", "Yes").index(s)/2 for s in symptoms]
        feature_names = ["Polyuria", "Polydipsia", "Fatigue", "BlurredVision", "SlowHealing"]
        show_input_vs_average_chart(user_values, feature_names, "saved_models/diabetes_symptoms.csv", "Diabetes Symptoms vs Dataset Average")


        if prob > 0.5:
            st.warning("Your symptoms suggest a possible risk of Diabetes.")
            st.markdown("""
            ### 🩺 Suggested Actions:
            - Schedule a fasting blood sugar test or HbA1c test.
            - Reduce intake of processed sugars and carbs.
            - Stay physically active for at least 30 minutes a day.
            - Increase fiber and whole grains in your diet.
            - Monitor your weight regularly.
            """)
        else:
            st.info("Symptoms are minimal. Keep monitoring your health.")
            st.markdown("""
            ### 💡 Tips to Stay Healthy:
            - Maintain a balanced diet with low sugar content.
            - Exercise regularly to improve insulin sensitivity.
            - Keep a regular sleep schedule.
            - Avoid stress and stay hydrated.
            """)


# Heart Disease - Clinical Reports
elif selected == "Heart Disease Prediction using Clinical Reports":
    st.header("❤️ Heart Disease Prediction from Clinical Reports")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=1)
        sex = st.number_input("Sex (1 = male; 0 = female)", 0, 1)
        cp = st.number_input("Chest Pain types (0-3)", 0, 3)
        trestbps = st.number_input("Resting Blood Pressure")
    with col2:
        chol = st.number_input("Serum Cholestoral in mg/dl")
        fbs = st.number_input("Fasting Blood Sugar > 120 mg/dl (1 = true; 0 = false)", 0, 1)
        restecg = st.number_input("Resting ECG results (0-2)", 0, 2)
        thalach = st.number_input("Max Heart Rate Achieved")
    with col3:
        exang = st.number_input("Exercise Induced Angina (1 = yes; 0 = no)", 0, 1)
        oldpeak = st.number_input("ST depression induced by exercise")
        slope = st.number_input("Slope of peak exercise ST segment (0-2)", 0, 2)
        ca = st.number_input("Major vessels colored by flourosopy (0-4)", 0, 4)
        thal = st.number_input("Thal (0 = normal; 1 = fixed defect; 2 = reversible)", 0, 2)

    # THIS BLOCK SHOULD BE INDENTED INSIDE THE ELIF
    if st.button("Predict Heart Disease"):
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach,
                                exang, oldpeak, slope, ca, thal]])
        prob = heart_disease_model.predict_proba(input_data)[0][1]
        st.success(f"❤️ Probability of Heart Disease: {prob*100:.2f}%")

        user_values = [age, sex, cp, trestbps, chol, fbs, restecg, thalach,
                       exang, oldpeak, slope, ca, thal]
        feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                         'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

        show_input_vs_average_chart(user_values, feature_names, "saved_models/heart.csv", "Heart Input vs Dataset Average")

        if prob > 0.5:
            st.warning("High risk detected. Please seek medical attention.")
        else:
            st.info("Low risk. Maintain a heart-healthy routine!")
# Heart Disease - Symptoms
elif selected == "Heart Disease Prediction using Symptoms":
    st.header("❤️ Heart Disease Prediction from Symptoms")

    options = ["No", "Sometimes", "Yes"]
    chest_pain = st.selectbox("Do you feel chest pain?", options)
    breathless = st.selectbox("Do you get breathless during activity?", options)
    dizziness = st.selectbox("Do you feel dizzy or fatigued?", options)
    irregular_heartbeat = st.selectbox("Do you have an irregular heartbeat?", options)
    swelling = st.selectbox("Do you experience swelling in ankles or feet?", options)

    symptoms = [chest_pain, breathless, dizziness, irregular_heartbeat, swelling]
    score = sum(["No", "Sometimes", "Yes"].index(s)/2 for s in symptoms)

    if st.button("Estimate Heart Disease Risk"):
        prob = score / len(symptoms)
        st.success(f"❤️ Estimated Probability of Heart Disease: {prob*100:.2f}%")

        user_values = [("No", "Sometimes", "Yes").index(s)/2 for s in symptoms]
        feature_names = ["ChestPain", "Breathlessness", "Dizziness", "IrregularHeartbeat", "Swelling"]
        show_input_vs_average_chart(user_values, feature_names, "saved_models/heart_symptoms.csv", "Heart Disease Symptoms vs Dataset Average")

        if prob > 0.5:
            st.warning("You may be at risk for heart-related issues.")
            st.markdown("""
            ### 🫀 Suggested Actions:
            - Schedule an ECG or stress test with a cardiologist.
            - Limit saturated fats, sodium, and processed foods.
            - Monitor blood pressure and cholesterol levels.
            - Quit smoking and limit alcohol intake.
            - Incorporate daily aerobic exercise like walking or swimming.
            """)
        else:
            st.info("Low risk based on symptoms. Keep taking care of your heart.")
            st.markdown("""
            ### ❤️ Healthy Heart Tips:
            - Eat heart-friendly foods like oats, nuts, and leafy greens.
            - Get regular checkups even if you feel fine.
            - Manage stress through meditation or hobbies.
            - Track family history and keep it in mind during screenings.
            """)
# Parkinson's - Clinical Reports
elif selected == "Parkinson's Disease Prediction using Clinical Reports":
    st.header("🧠 Parkinson's Disease Prediction from Clinical Reports")

    col1, col2 = st.columns(2)
    with col1:
        fo = st.number_input("MDVP:Fo(Hz)")
        fhi = st.number_input("MDVP:Fhi(Hz)")
        flo = st.number_input("MDVP:Flo(Hz)")
        jitter = st.number_input("MDVP:Jitter(%)")
        shimmer = st.number_input("MDVP:Shimmer")
    with col2:
        rap = st.number_input("MDVP:RAP")
        ppq = st.number_input("MDVP:PPQ")
        ddfa = st.number_input("Jitter:DDP")
        hnr = st.number_input("HNR")
        rpde = st.number_input("RPDE")

    if st.button("Predict Parkinson's"):
        input_data = np.array([[fo, fhi, flo, jitter, shimmer, rap, ppq, ddfa, hnr, rpde]])
        prob = parkinsons_model.predict_proba(input_data)[0][1]
        st.success(f"🧠 Probability of Parkinson's Disease: {prob*100:.2f}%")

        if prob > 0.5:
            st.warning("Possible signs of Parkinson's. Early diagnosis helps.")
        else:
            st.info("Low risk detected. Keep tracking your health.")

        user_values = [fo, fhi, flo, jitter, shimmer, rap, ppq, ddfa, hnr, rpde]
        feature_names = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 
                         'MDVP:Shimmer', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'HNR', 'RPDE']
        show_input_vs_average_chart(user_values, feature_names, "saved_models/parkinsons.csv", "Parkinson's Input vs Dataset Average")

# Parkinson's - Symptoms
elif selected == "Parkinson's Disease Prediction using Symptoms":
    st.header("🧠 Parkinson's Disease Prediction from Symptoms")

    options = ["No", "Sometimes", "Yes"]
    tremors = st.selectbox("Do you have hand tremors?", options)
    stiffness = st.selectbox("Do you feel stiffness in limbs?", options)
    balance = st.selectbox("Do you face balance issues?", options)
    small_writing = st.selectbox("Has your handwriting become smaller than usual?", options)
    speech = st.selectbox("Do you speak in a soft or slurred voice?", options)

    symptom_values = [tremors, stiffness, balance, small_writing, speech]
    mapping = {"No": 0, "Sometimes": 0.5, "Yes": 1}
    symptom_encoded = [[mapping[val] for val in symptom_values]]

    if st.button("Estimate Parkinson's Risk"):
        prob = parkinsons_symptom_model.predict_proba(symptom_encoded)[0][1]
        st.success(f"🧠 Estimated Probability of Parkinson's: {prob*100:.2f}%")

        user_values = [("No", "Sometimes", "Yes").index(s)/2 for s in symptom_values]
        feature_names = ["Tremors", "Muscle_Stiffness", "Balance_Problems", "Handwriting_Changes", "Speech_Changes"]
        show_input_vs_average_chart(user_values, feature_names, "saved_models/parkinsons_symptom_reduced.csv", "Parkinson's Symptoms vs Dataset Average")


        if prob > 0.5:
            st.warning("Symptoms align with Parkinson’s. Please consult a neurologist.")
            st.markdown("""
            ### 🧠 Suggested Actions:
            - See a neurologist for a clinical exam and possible dopamine scan.
            - Start light stretching, yoga, or physiotherapy if stiffness occurs.
            - Keep a symptom diary to track progression.
            - Consider joining a Parkinson’s support group.
            - Maintain a nutrient-rich diet and hydrate well.
            """)
        else:
            st.info("Symptoms are minimal. Stay healthy and observant.")
            st.markdown("""
            ### 🧠 Brain Health Tips:
            - Engage in brain games or puzzles daily.
            - Maintain good posture and regular physical activity.
            - Stay social to reduce cognitive decline risk.
            - Keep a regular sleep schedule and reduce screen time at night.
            """)
