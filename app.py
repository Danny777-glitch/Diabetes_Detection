import streamlit as st
import pickle
import numpy as np

st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩸",
    layout="wide"
)

model = pickle.load(open("diabetes_nb_model.pkl", "rb"))
scaler = pickle.load(open("diabetes_scaler.pkl", "rb"))

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #090d16, #111827, #070a12);
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #ef4444;
    text-shadow: 0 0 10px rgba(239, 68, 68, 0.3);
    margin-bottom: 5px;
}
.sub-title {
    text-align: center;
    font-size: 18px;
    color: #94a3b8;
    margin-bottom: 35px;
}
.card {
    background: rgba(17, 24, 39, 0.7);
    padding: 25px;
    border-radius: 16px;
    border: 1px solid rgba(239, 68, 68, 0.15);
    box-shadow: 0px 8px 32px rgba(0, 0, 0, 0.5);
    margin-bottom: 20px;
}
.stButton>button {
    width: 100%;
    height: 55px;
    border-radius: 12px;
    background: #ef4444;
    color: #ffffff;
    font-size: 20px;
    font-weight: bold;
    border: none;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(239, 68, 68, 0.2);
}
.stButton>button:hover {
    background: #dc2626;
    box-shadow: 0 4px 25px rgba(239, 68, 68, 0.4);
    transform: translateY(-2px);
}
.result-badge {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🩸 CyberHealth Diabetes Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Simple AI System for Health Risk Assessment</p>', unsafe_allow_html=True)

st.sidebar.title("⚡ Model Information")
st.sidebar.success("Algorithm: Naive Bayes")
st.sidebar.metric("Accuracy", "92.44%")
st.sidebar.metric("Cross Validation", "92.40%")
st.sidebar.divider()
st.sidebar.info(
    """
    **Optimization Configuration:**
    - Hyperparameters: var_smoothing = 1.0
    - CV Strategy: 5-Fold
    - Source: Diabetes Prediction Dataset
    """
)

left, right = st.columns(2)

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h3 style='color:#ef4444;margin-top:0;'>📋 Patient Profile & Vitals</h3>", unsafe_allow_html=True)
    
    age = st.slider("Age", 1, 100, 45)
    
    hypertension = st.selectbox(
        "Do you have Hypertension (High BP)?",
        options=[0, 1],
        format_func=lambda x: "🔴 Yes" if x == 1 else "🟢 No",
        index=0
    )
    
    heart_disease = st.selectbox(
        "Do you have any Heart Disease?",
        options=[0, 1],
        format_func=lambda x: "🔴 Yes" if x == 1 else "🟢 No",
        index=0
    )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h3 style='color:#ef4444;margin-top:0;'>🧪 Clinical Lab Parameters</h3>", unsafe_allow_html=True)
    
    bmi = st.slider("BMI Score", 10.0, 60.0, 27.3, step=0.1)
    hba1c = st.slider("HbA1c Level (3-Month Average Sugar)", 3.5, 9.0, 5.5, step=0.1)
    glucose = st.slider("Blood Glucose Level (Current)", 50, 300, 130, step=1)
    st.markdown('</div>', unsafe_allow_html=True)

predict_btn = st.button("🩸 Run Health Diagnostic Scan")

if predict_btn:
    input_vector = np.array([[age, hypertension, heart_disease, bmi, hba1c, glucose]])
    scaled_vector = scaler.transform(input_vector)
    
    prediction = model.predict(scaled_vector)[0]
    
    st.markdown("<h2 style='color:#ffffff;'>📊 Assessment Report</h2>", unsafe_allow_html=True)
    
    if prediction == 1:
        st.error("🚨 ALERT: Diabetes Threat Pattern Detected!")
        
        st.markdown("""
        <div class="result-badge" style="background:#7f1d1d; color:#f87171; border: 1px solid #f8717144;">
            ⚠️ RISK RATING ASSESSMENT: HIGH INTENSITY PROFILE
        </div>
        """, unsafe_allow_html=True)
        
    else:
        st.success("✅ SAFE: Low Risk Health Status Verified!")
        
        st.markdown("""
        <div class="result-badge" style="background:#14532d; color:#4ade80; border: 1px solid #4ade8044;">
            🛡️ INTEGRITY STATUS ASSESSMENT: NEGATIVE / SAFE PROFILE
        </div>
        """, unsafe_allow_html=True)

st.divider()
st.caption("Developed using Streamlit ❤️")