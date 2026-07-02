import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="MindGuard AI - Mental Health Risk Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

/* Global resets & font */
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

/* Gradient text effect for headers */
.main-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
    padding-top: 10px;
}

.sub-title {
    font-size: 1.1rem;
    color: #6b7280;
    text-align: center;
    margin-bottom: 1.8rem;
}

/* Sidebar Custom Styling */
section[data-testid="stSidebar"] {
    background-color: #0f172a !important; /* Dark navy slate */
    color: #f8fafc !important;
}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
    color: #f1f5f9 !important;
}

/* Custom styled tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    justify-content: center;
    margin-bottom: 15px;
}

.stTabs [data-baseweb="tab"] {
    height: 50px;
    white-space: pre-wrap;
    background-color: rgba(99, 102, 241, 0.05) !important;
    border-radius: 10px !important;
    color: #4f46e5 !important;
    padding: 0px 25px !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    transition: all 0.3s !important;
    font-weight: 500 !important;
}

.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(99, 102, 241, 0.12) !important;
    color: #4f46e5 !important;
    transform: translateY(-1px);
}

.stTabs [aria-selected="true"] {
    background-color: #6366f1 !important;
    color: white !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.35) !important;
}

/* Card layout containers */
.input-card {
    background: rgba(255, 255, 255, 0.7);
    backdrop-filter: blur(10px);
    border-radius: 16px;
    padding: 24px;
    border: 1px solid rgba(255, 255, 255, 0.3);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.03);
    margin-bottom: 20px;
}

/* Styled prediction button */
div.stButton > button:first-child {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
    color: white !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    padding: 14px 28px !important;
    border-radius: 12px !important;
    border: none !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4) !important;
    width: 100% !important;
    transition: all 0.3s ease !important;
    cursor: pointer;
}

div.stButton > button:first-child:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 25px rgba(99, 102, 241, 0.6) !important;
    background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%);
}

/* Results panel styling */
.result-card {
    padding: 26px;
    border-radius: 16px;
    margin: 20px 0;
    box-shadow: 0 12px 40px rgba(31, 38, 135, 0.08);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.2);
    transition: all 0.3s ease;
}

.result-yes {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.08) 0%, rgba(244, 63, 94, 0.03) 100%);
    border-left: 8px solid #f43f5e;
}

.result-no {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(16, 185, 129, 0.03) 100%);
    border-left: 8px solid #10b981;
}

/* Dynamic gauge/progress elements */
.gauge-container {
    background: rgba(255, 255, 255, 0.9);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    border: 1px solid rgba(0, 0, 0, 0.05);
    margin-top: 10px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.02);
}

.gauge-title {
    font-size: 13px;
    font-weight: 700;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}

.gauge-val-high {
    font-size: 52px;
    font-weight: 800;
    color: #f43f5e;
    margin: 5px 0;
}

.gauge-val-low {
    font-size: 52px;
    font-weight: 800;
    color: #10b981;
    margin: 5px 0;
}

.progress-bar-bg {
    background-color: #f1f5f9;
    border-radius: 10px;
    height: 14px;
    width: 100%;
    overflow: hidden;
    margin: 15px 0;
}

.progress-bar-fill-high {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #f43f5e 0%, #fb7185 100%);
}

.progress-bar-fill-low {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #10b981 0%, #34d399 100%);
}

.disclaimer {
    font-size: 11px;
    color: #9ca3af;
    text-align: center;
    margin-top: 40px;
    border-top: 1px solid rgba(0,0,0,0.05);
    padding-top: 20px;
    line-height: 1.5;
}

/* Custom styled dropdown selectors */
div[data-baseweb="select"] {
    border-radius: 10px !important;
}

/* Sidebar Feature Importance Styling */
.metric-box {
    background-color: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 12px;
    text-align: center;
}

.metric-val {
    font-size: 24px;
    font-weight: 700;
    color: #a855f7;
}

.metric-label {
    font-size: 12px;
    color: #94a3b8;
    text-transform: uppercase;
}
</style>
""", unsafe_allow_html=True)

# Cache model loading for speed and performance
@st.cache_resource
def load_saved_model():
    pickle_path = "model.pkl"
    if not os.path.exists(pickle_path):
        return None
    with open(pickle_path, 'rb') as f:
        return pickle.load(f)

model_data = load_saved_model()

# Main Title & Sub-header
st.markdown("<h1 class='main-title'>MindGuard AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Predictive Stress & Mental Health Analysis Powered by Random Forest</p>", unsafe_allow_html=True)

if model_data is None:
    st.error("⚠️ Model file `model.pkl` could not be loaded. Please run the `train.py` training script first to save the model and mappings.")
    st.stop()

# Extract model properties
model = model_data['model']
mappings = model_data['mappings']
target_mapping = model_data['target_mapping']
features = model_data['features']

# Feature names human-readable mapping
feature_labels = {
    'Gender': 'Gender Profile',
    'Country': 'Country of Residence',
    'Occupation': 'Professional Occupation',
    'self_employed': 'Are you Self-Employed?',
    'family_history': 'Family History of Mental Illness',
    'Days_Indoors': 'Days Spent Indoors Recently',
    'Growing_Stress': 'Experiencing Growing Stress?',
    'Changes_Habits': 'Noticed Changes in Daily Habits?',
    'Mental_Health_History': 'Personal History of Mental Health Conditions',
    'Mood_Swings': 'Intensity/Frequency of Mood Swings',
    'Coping_Struggles': 'Struggling to Cope with Daily Stress/Tasks?',
    'Work_Interest': 'Interest in Daily Work/Activities',
    'Social_Weakness': 'Feeling Socially Distant or Weak?',
    'mental_health_interview': 'Would you discuss mental health with a potential employer?',
    'care_options': 'Knowledge of Mental Health Support Options'
}

# Sidebar section
st.sidebar.markdown("<h2 style='text-align: center; color: white;'>🧠 MindGuard Analytics</h2>", unsafe_allow_html=True)
st.sidebar.write("Explore diagnostic stats and details of the model trained below.")

st.sidebar.markdown("### 📊 Model Metrics")
col_s1, col_s2 = st.sidebar.columns(2)
with col_s1:
    st.markdown("""
    <div class="metric-box">
        <div class="metric-val">73.28%</div>
        <div class="metric-label">Accuracy</div>
    </div>
    """, unsafe_allow_html=True)
with col_s2:
    st.markdown("""
    <div class="metric-box">
        <div class="metric-val">292k+</div>
        <div class="metric-label">Samples</div>
    </div>
    """, unsafe_allow_html=True)

# Feature Importance Chart
st.sidebar.markdown("### 🔑 Key Predictor Features")
importances = model.feature_importances_
feat_imp_df = pd.DataFrame({
    'Predictor': [feature_labels.get(f, f) for f in features],
    'Importance (%)': importances * 100
}).sort_values(by='Importance (%)', ascending=True).tail(5)

# Render a simple bar chart inside the sidebar
st.sidebar.bar_chart(
    feat_imp_df,
    x='Predictor',
    y='Importance (%)',
    width='stretch'
)

st.sidebar.info("💡 Top features include Country, Family History, and awareness of Care Options.")

# Main content: Questionnaire form
st.markdown("### 📝 Wellness Assessment Questionnaire")
st.write("Please fill in the details below to evaluate your mental health status.")

# Initialize dynamic options
user_selections = {}

# Section 1: Demographics & Professional Profile
st.markdown("#### 📂 Demographics & Professional Profile")
st.markdown("<div class='input-card'>", unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    # Gender
    col_name = 'Gender'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('Male') if 'Male' in options else 0,
        help="Select your gender profile."
    )
    
    # Country
    col_name = 'Country'
    options = sorted(list(mappings[col_name].keys()))
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('United States') if 'United States' in options else 0,
        help="Your country of residence."
    )
    
with col2:
    # Occupation
    col_name = 'Occupation'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('Corporate') if 'Corporate' in options else 0,
        help="Select the category that best represents your work style."
    )
    
    # Self-employed
    col_name = 'self_employed'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Are you currently working as self-employed or freelance?"
    )
st.markdown("</div>", unsafe_allow_html=True)

# Section 2: Behavior & Daily Mood Indicators
st.markdown("#### 📈 Behavior & Daily Mood Indicators")
st.markdown("<div class='input-card'>", unsafe_allow_html=True)
col3, col4 = st.columns(2)

with col3:
    # Days Indoors
    col_name = 'Days_Indoors'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('Go out Every day') if 'Go out Every day' in options else 0,
        help="Select typical duration spent indoors without going out."
    )
    
    # Growing Stress
    col_name = 'Growing_Stress'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Have you felt your levels of stress escalating recently?"
    )
    
    # Mood Swings
    col_name = 'Mood_Swings'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('Low') if 'Low' in options else 0,
        help="How intensely do you experience fluctuations in your mood?"
    )

    # Changes in Habits
    col_name = 'Changes_Habits'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Have you noticed significant adjustments to your regular routines, eating patterns, or sleep?"
    )
    
with col4:
    # Coping Struggles
    col_name = 'Coping_Struggles'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Are you experiencing challenges in coping with daily tasks or stress?"
    )
    
    # Work Interest
    col_name = 'Work_Interest'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('Yes') if 'Yes' in options else 0,
        help="Have you lost focus or interest in your job or activities recently?"
    )
    
    # Social Weakness
    col_name = 'Social_Weakness'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Have you felt vulnerable, distant, or disengaged when interacting socially?"
    )
st.markdown("</div>", unsafe_allow_html=True)

# Section 3: History & Support Systems
st.markdown("#### 🏥 History & Support Systems")
st.markdown("<div class='input-card'>", unsafe_allow_html=True)
col5, col6 = st.columns(2)

with col5:
    # Family History
    col_name = 'family_history'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Do any of your immediate family members have a history of mental illness?"
    )
    
    # Personal History
    col_name = 'Mental_Health_History'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Have you personally received treatment or support for mental health issues in the past?"
    )
    
with col6:
    # Care Options
    col_name = 'care_options'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('No') if 'No' in options else 0,
        help="Are you aware of employer-provided or community options for mental health assistance?"
    )
    
    # Interview Discussion
    col_name = 'mental_health_interview'
    options = list(mappings[col_name].keys())
    user_selections[col_name] = st.selectbox(
        feature_labels[col_name],
        options=options,
        index=options.index('Maybe') if 'Maybe' in options else 0,
        help="Would you feel comfortable discussing mental health issues during a job interview?"
    )
st.markdown("</div>", unsafe_allow_html=True)

# Submit button centered
st.write("")
btn_col1, btn_col2, btn_col3 = st.columns([1, 2, 1])
with btn_col2:
    submit_btn = st.button("🔮 Analyze Mental Health Risk Profile")

# Action on button click
if submit_btn:
    # Convert inputs to model encoding format
    input_encoded = {}
    for col in features:
        selected_val = user_selections[col]
        # Match using mapping dictionary
        input_encoded[col] = mappings[col][selected_val]
        
    # Construct input dataframe
    input_df = pd.DataFrame([input_encoded])[features]
    
    # Run prediction and predict_proba
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    
    # Target value (Treatment Needing corresponds to 'Yes', which is mapped to 1)
    yes_prob = probabilities[1] * 100
    
    st.markdown("---")
    st.markdown("### 📊 Diagnostic Evaluation Results")
    
    # Split output display in columns
    res_col1, res_col2 = st.columns([2, 1])
    
    with res_col1:
        if prediction == 1:
            st.markdown(f"""
            <div class="result-card result-yes">
                <h3 style="color: #e11d48; margin-top:0;">💡 Treatment & Support Recommended</h3>
                <p style="font-size: 15px; line-height: 1.6; color: #374151;">
                    Our predictive model indicates a <strong>high probability ({yes_prob:.1f}%)</strong> that you may be experiencing stress or symptoms that would benefit from professional attention or therapy.
                </p>
                <h4 style="color: #881337; margin-top: 15px; margin-bottom: 5px;">🚀 Recommended Next Steps:</h4>
                <ul style="color: #4b5563; font-size: 14px; margin-left: 20px; line-height: 1.5;">
                    <li><strong>Consult a professional:</strong> Reach out to a therapist, psychiatrist, or counselor to discuss your feelings.</li>
                    <li><strong>Employer Resources:</strong> Check if your workplace provides an Employee Assistance Program (EAP) for free therapy sessions.</li>
                    <li><strong>Take structured breaks:</strong> If possible, schedule regular screen-free periods and prioritize 7-8 hours of sleep.</li>
                    <li><strong>Practice Mindfulness:</strong> Consider basic mindfulness exercises or deep-breathing methods for 5-10 minutes daily.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-no">
                <h3 style="color: #059669; margin-top:0;">✅ Low Risk Profile Detected</h3>
                <p style="font-size: 15px; line-height: 1.6; color: #374151;">
                    Our predictive model indicates a <strong>low probability ({yes_prob:.1f}%)</strong> of requiring clinical mental health treatment or clinical support at this time.
                </p>
                <h4 style="color: #064e3b; margin-top: 15px; margin-bottom: 5px;">🌟 Tips for Maintaining Wellness:</h4>
                <ul style="color: #4b5563; font-size: 14px; margin-left: 20px; line-height: 1.5;">
                    <li><strong>Stay active:</strong> Dedicate 20-30 minutes to physical exercises or walking outdoors.</li>
                    <li><strong>Maintain social bonds:</strong> Keep up active connections with friends, family, and coworkers.</li>
                    <li><strong>Stress management:</strong> Continue practicing healthy boundaries between personal life and workplace responsibilities.</li>
                    <li><strong>Monitor wellbeing:</strong> Keep a regular check on your mood and stress levels to prevent future burnout.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
    with res_col2:
        val_class = "gauge-val-high" if prediction == 1 else "gauge-val-low"
        fill_class = "progress-bar-fill-high" if prediction == 1 else "progress-bar-fill-low"
        
        st.markdown(f"""
        <div class="gauge-container">
            <div class="gauge-title">Treatment Needing Risk</div>
            <div class="{val_class}">{yes_prob:.1f}%</div>
            <div class="progress-bar-bg">
                <div class="{fill_class}" style="width: {yes_prob}%;"></div>
            </div>
            <div style="font-size: 13px; color: #6b7280; font-weight: 500;">
                Based on survey responses analysis
            </div>
        </div>
        """, unsafe_allow_html=True)

# General medical disclaimer
st.markdown("""
<div class="disclaimer">
    <strong>Disclaimer:</strong> This application is powered by an AI machine learning classifier (Random Forest) trained on survey statistics. It is designed solely for informational, screening, and educational purposes. It does NOT constitute medical advice, clinical diagnosis, or a treatment recommendation. If you are experiencing distress, depression, or severe anxiety, please reach out to licensed healthcare providers or professional support hotlines immediately.
</div>
""", unsafe_allow_html=True)
