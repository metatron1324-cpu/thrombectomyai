import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

st.set_page_config(
    page_title="StrokAI - Thrombectomy Outcome Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base, '..', 'model')
    rf = joblib.load(os.path.join(model_dir, 'rf_model.joblib'))
    xgb = joblib.load(os.path.join(model_dir, 'xgb_model.joblib'))
    with open(os.path.join(model_dir, 'model_metadata.json'), 'r') as f:
        meta = json.load(f)
    return rf, xgb, meta

rf_model, xgb_model, metadata = load_models()
FEATURES = metadata['feature_names']
MEDIANS = metadata['median_values']

def predict_outcome(patient_data):
    df = pd.DataFrame([patient_data])
    for col in FEATURES:
        if col not in df.columns:
            df[col] = MEDIANS.get(col, 0)
    df = df[FEATURES]
    rf_prob = rf_model.predict_proba(df)[:, 1][0]
    xgb_prob = xgb_model.predict_proba(df)[:, 1][0]
    ensemble_prob = (rf_prob + xgb_prob) / 2
    return {'ensemble': ensemble_prob, 'random_forest': rf_prob, 'xgboost': xgb_prob, 'input_df': df}

st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1a73e8; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1.1rem; color: #5f6368; margin-bottom: 2rem; }
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 12px; color: white; text-align: center; }
    .metric-good { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); padding: 1.5rem; border-radius: 12px; color: white; text-align: center; }
    .metric-bad { background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%); padding: 1.5rem; border-radius: 12px; color: white; text-align: center; }
    .section-title { font-size: 1.3rem; font-weight: 600; color: #202124; border-left: 4px solid #1a73e8; padding-left: 12px; margin: 1.5rem 0 1rem; }
    .info-box { background: #e8f0fe; border-radius: 8px; padding: 1rem; border-left: 4px solid #1a73e8; margin: 1rem 0; }
    div[data-testid="stSidebar"] { background: #f8f9fa; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧠 StrokAI")
    st.markdown("Mechanical Thrombectomy\nOutcome Predictor")
    st.divider()
    page = st.radio("Navigation", ["🏠 Home", "📋 Patient Input & Prediction", "🔄 Treatment Simulation"], label_visibility="collapsed")
    st.divider()
    st.markdown("##### Model Performance")
    perf = metadata['model_performance']['Ensemble (RF+XGB)']
    st.metric("AUC", f"{perf['auc']:.3f}")
    st.metric("Accuracy", f"{perf['accuracy']:.1%}")
    st.metric("Precision", f"{perf['precision']:.1%}")
    st.divider()
    st.caption("Based on KoNES Multi-center\nThrombectomy Registry (n=469)")
    st.caption("v1.0 - Research Use Only")

if page == "🏠 Home":
    st.markdown('<p class="main-header">🧠 StrokAI - Thrombectomy Outcome Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered clinical decision support system for predicting functional outcome after mechanical thrombectomy in acute ischemic stroke</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card"><h2>469</h2><p>Training Patients</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h2>5</h2><p>Multi-center Hospitals</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h2>{perf["auc"]:.2f}</h2><p>Ensemble AUC</p></div>', unsafe_allow_html=True)
    st.markdown("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-title">About This App</div>', unsafe_allow_html=True)
        st.markdown("This application predicts the functional outcome (mRS ≤ 2) at discharge for acute ischemic stroke (AIS) patients who underwent mechanical thrombectomy.\n\nThe prediction model is an ensemble of Random Forest and XGBoost, trained on the KoNES (Korean Neuroendovascular Society) multi-center thrombectomy registry data.")
        st.markdown('<div class="section-title">How to Use</div>', unsafe_allow_html=True)
        st.markdown('1. Select "📋 Patient Input & Prediction" from the left menu\n2. Enter patient demographics, medical history, lab findings, and procedure details\n3. Click "Predict Outcome" button\n4. Review prediction results and key contributing factors\n5. Use "🔄 Treatment Simulation" to compare different thrombectomy methods')
    with c2:
        st.markdown('<div class="section-title">Thrombectomy Method Classification</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({'Code': ['CC','CS','SC','SS'], '1st Attempt': ['Contact Aspiration','Contact Aspiration','Stent Retrieval','Stent Retrieval'], '2nd Rescue': ['Contact Aspiration','Stent Retrieval','Contact Aspiration','Stent Retrieval']}), hide_index=True, use_container_width=True)
        st.markdown('<div class="section-title">Top Predictive Features</div>', unsafe_allow_html=True)
        for i, feat in enumerate(['Initial NIHSS','Age','Smoking','HTN','Complications','Etiology (CE)','Onset-to-Puncture Time','HDL','PT_INR','CRP'], 1):
            st.progress(max(10, 100 - i*8)/100, text=f"{i}. {feat}")

elif page == "📋 Patient Input & Prediction":
    st.markdown('<p class="main-header">📋 Patient Data Input</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enter patient information to predict functional outcome at discharge</p>', unsafe_allow_html=True)
    patient = {}
    st.markdown('<div class="section-title">1. Patient Demographics</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    with c1: patient['sex'] = st.selectbox("Sex", [1,0], format_func=lambda x: "Male" if x==1 else "Female")
    with c2: patient['age'] = st.number_input("Age (years)", min_value=18, max_value=100, value=68, step=1)
    with c3: patient['weight'] = st.number_input("Weight (kg)", min_value=30.0, max_value=150.0, value=65.0, step=0.5)
    with c4: patient['Initial NIHSS'] = st.number_input("Initial NIHSS", min_value=0, max_value=42, value=12, step=1)
    c1,c2 = st.columns(2)
    with c1: patient['SBP'] = st.number_input("SBP (mmHg)", min_value=60, max_value=250, value=140, step=1)
    with c2: patient['DBP'] = st.number_input("DBP (mmHg)", min_value=30, max_value=150, value=80, step=1)
    st.markdown('<div class="section-title">2. Past Medical History</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        patient['HTN'] = st.selectbox("Hypertension", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['DM'] = st.selectbox("Diabetes Mellitus", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    with c2:
        patient['Af'] = st.selectbox("Atrial Fibrillation", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['Dyslipidemia'] = st.selectbox("Dyslipidemia", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    with c3:
        patient['Ischemic stroke'] = st.selectbox("Previous Ischemic Stroke", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['Hemorrhagic stroke'] = st.selectbox("Previous Hemorrhagic Stroke", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    with c4:
        patient['Coronary disease'] = st.selectbox("Coronary Disease", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['Smoking'] = st.selectbox("Smoking", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    st.markdown('<div class="section-title">3. Stroke Etiology (TOAST Classification)</div>', unsafe_allow_html=True)
    etiology = st.selectbox("Etiology", ["Large Artery Atherosclerosis (LAA)","Cardioembolism (CE)","Undetermined","Other"])
    patient['etiology_LAA'] = 1 if "LAA" in etiology else 0
    patient['etiology_CE'] = 1 if "CE" in etiology else 0
    patient['etiology_Undeter'] = 1 if "Undetermined" in etiology else 0
    c1,c2,c3 = st.columns(3)
    with c1: patient['pre_anticoagulants'] = st.selectbox("Pre-admission Anticoagulants", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    with c2: patient['Pre-statin'] = st.selectbox("Pre-admission Statin", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    with c3: patient['Thrombolysis'] = st.selectbox("IV Thrombolysis (tPA)", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    st.markdown('<div class="section-title">4. Laboratory Findings</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        patient['WBC'] = st.number_input("WBC (x10³/μL)", min_value=0.0, max_value=50.0, value=8.0, step=0.1, format="%.2f")
        patient['RBC'] = st.number_input("RBC (x10⁶/μL)", min_value=0.0, max_value=10.0, value=4.5, step=0.01, format="%.2f")
        patient['Hb'] = st.number_input("Hb (g/dL)", min_value=0.0, max_value=25.0, value=13.5, step=0.1, format="%.1f")
        patient['Hct'] = st.number_input("Hct (%)", min_value=0.0, max_value=70.0, value=40.0, step=0.1, format="%.1f")
    with c2:
        patient['Platelet'] = st.number_input("Platelet (x10³/μL)", min_value=0.0, max_value=1000.0, value=220.0, step=1.0)
        patient['PT_INR'] = st.number_input("PT INR", min_value=0.5, max_value=10.0, value=1.0, step=0.01, format="%.2f")
        patient['aPTT'] = st.number_input("aPTT (sec)", min_value=10.0, max_value=100.0, value=28.0, step=0.1, format="%.1f")
        patient['Glucose'] = st.number_input("Glucose (mg/dL)", min_value=30.0, max_value=600.0, value=120.0, step=1.0)
    with c3:
        patient['Cholesterol'] = st.number_input("Total Cholesterol (mg/dL)", min_value=50.0, max_value=400.0, value=180.0, step=1.0)
        patient['HDL'] = st.number_input("HDL (mg/dL)", min_value=10.0, max_value=150.0, value=50.0, step=1.0)
        patient['TG'] = st.number_input("TG (mg/dL)", min_value=20.0, max_value=1000.0, value=120.0, step=1.0)
        patient['LDL'] = st.number_input("LDL (mg/dL)", min_value=10.0, max_value=300.0, value=100.0, step=1.0)
    with c4:
        patient['CRP'] = st.number_input("CRP (mg/dL)", min_value=0.0, max_value=30.0, value=0.5, step=0.01, format="%.2f")
    st.markdown('<div class="section-title">5. Thrombectomy Procedure Information</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        location = st.selectbox("Occlusion Location", ["Anterior Circulation","Posterior Circulation"])
        patient['location_ant'] = 1 if "Anterior" in location else 0
        patient['location_post'] = 1 if "Posterior" in location else 0
    with c2:
        patient['Onet_to_puncture_time'] = st.number_input("Onset-to-Puncture Time (min)", min_value=0, max_value=1440, value=240, step=10)
    c1,c2 = st.columns(2)
    with c1:
        method = st.selectbox("Thrombectomy Method", ["SS: Stent Retrieval + Stent Retrieval","SC: Stent Retrieval + Contact Aspiration","CS: Contact Aspiration + Stent Retrieval","CC: Contact Aspiration + Contact Aspiration"])
        method_code = method.split(":")[0].strip()
        for m in ['CC','CS','SC','SS']: patient[f'method_{m}'] = 1 if m == method_code else 0
    with c2:
        st.markdown("##### Additional Devices")
        patient['device_BGC'] = st.selectbox("Balloon Guiding Catheter (BGC)", [0,1], format_func=lambda x: "Used" if x==1 else "Not used")
        patient['device_Carotid_stent'] = st.selectbox("Carotid Stent", [0,1], format_func=lambda x: "Used" if x==1 else "Not used")
        patient['device_Intracranial_stent'] = st.selectbox("Intracranial Stent", [0,1], format_func=lambda x: "Used" if x==1 else "Not used")
    c1,c2 = st.columns(2)
    with c1: patient['Complications'] = st.selectbox("Procedural Complications", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    with c2: patient['post_medications'] = st.selectbox("Post-procedure Medications", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
    st.markdown("---")
    if st.button("🔮 Predict Outcome", type="primary", use_container_width=True):
        result = predict_outcome(patient)
        prob = result['ensemble']
        st.markdown("---")
        st.markdown('<div class="section-title">📊 Prediction Results</div>', unsafe_allow_html=True)
        c1,c2,c3 = st.columns([2,1,1])
        with c1:
            css_class = "metric-good" if prob >= 0.5 else "metric-bad"
            st.markdown(f'<div class="{css_class}"><h1>{prob:.1%}</h1><h3>Good Functional Outcome Probability</h3><p>mRS ≤ 2 at Discharge</p></div>', unsafe_allow_html=True)
        with c2:
            st.metric("Random Forest", f"{result['random_forest']:.1%}")
            st.metric("XGBoost", f"{result['xgboost']:.1%}")
        with c3:
            st.metric("Ensemble", f"{result['ensemble']:.1%}")
            st.metric("Predicted Outcome", "Good (mRS ≤ 2)" if prob >= 0.5 else "Poor (mRS > 2)")
        st.markdown('<div class="section-title">📈 Key Contributing Factors</div>', unsafe_allow_html=True)
        importance = xgb_model.get_booster().get_score(importance_type='gain')
        imp_df = pd.DataFrame([{'Feature': k, 'Importance': v} for k, v in importance.items()]).sort_values('Importance', ascending=True).tail(15)
        st.bar_chart(imp_df.set_index('Feature')['Importance'], horizontal=True)
        st.markdown('<div class="section-title">📋 Patient Summary</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({'Item': ['Age','Sex','Initial NIHSS','Occlusion Location','Thrombectomy Method','Onset-to-Puncture','IV tPA','BGC','Complications'], 'Value': [f"{patient['age']} years",'Male' if patient['sex']==1 else 'Female',str(patient['Initial NIHSS']),location,method,f"{patient['Onet_to_puncture_time']} min",'Yes' if patient['Thrombolysis']==1 else 'No','Used' if patient['device_BGC']==1 else 'Not used','Yes' if patient['Complications']==1 else 'No']}), hide_index=True, use_container_width=True)
        st.session_state['last_patient'] = patient.copy()
        st.session_state['last_result'] = prob

elif page == "🔄 Treatment Simulation":
    st.markdown('<p class="main-header">🔄 Treatment Simulation</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Compare how different thrombectomy methods affect patient outcome</p>', unsafe_allow_html=True)
    if 'last_patient' not in st.session_state:
        st.markdown('<div class="info-box">⚠️ Please go to "📋 Patient Input & Prediction" first and enter patient data. Patient data will be automatically transferred to this page.</div>', unsafe_allow_html=True)
        st.stop()
    base_patient = st.session_state['last_patient']
    st.markdown('<div class="section-title">Adjustable Simulation Parameters</div>', unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1: sim_nihss = st.number_input("Initial NIHSS (Simulation)", value=int(base_patient['Initial NIHSS']), min_value=0, max_value=42)
    with c2: sim_time = st.number_input("Onset-to-Puncture Time (min)", value=int(base_patient['Onet_to_puncture_time']), min_value=0, max_value=1440, step=10)
    with c3: sim_tpa = st.selectbox("IV Thrombolysis", [0,1], index=int(base_patient.get('Thrombolysis',0)), format_func=lambda x: "Yes" if x==1 else "No")
    st.markdown('<div class="section-title">Outcome Comparison by Thrombectomy Method</div>', unsafe_allow_html=True)
    methods = {'SS':'Stent Retrieval + Stent Retrieval','SC':'Stent Retrieval + Contact Aspiration','CS':'Contact Aspiration + Stent Retrieval','CC':'Contact Aspiration + Contact Aspiration'}
    sim_results = []
    for code, desc in methods.items():
        sim_patient = base_patient.copy()
        sim_patient['Initial NIHSS'] = sim_nihss
        sim_patient['Onet_to_puncture_time'] = sim_time
        sim_patient['Thrombolysis'] = sim_tpa
        for m in ['CC','CS','SC','SS']: sim_patient[f'method_{m}'] = 1 if m == code else 0
        result = predict_outcome(sim_patient)
        sim_results.append({'Method': f"{code}: {desc}", 'Probability': result['ensemble'], 'RF': result['random_forest'], 'XGB': result['xgboost']})
    sim_df = pd.DataFrame(sim_results)
    st.bar_chart(sim_df[['Method','Probability']].set_index('Method'), horizontal=True)
    display_df = sim_df.copy()
    display_df['Probability'] = display_df['Probability'].apply(lambda x: f"{x:.1%}")
    display_df['RF'] = display_df['RF'].apply(lambda x: f"{x:.1%}")
    display_df['XGB'] = display_df['XGB'].apply(lambda x: f"{x:.1%}")
    st.dataframe(display_df, hide_index=True, use_container_width=True)
    st.markdown('<div class="section-title">Outcome Comparison by Device Usage</div>', unsafe_allow_html=True)
    devices = {'device_BGC':'Balloon Guiding Catheter','device_Carotid_stent':'Carotid Stent','device_Intracranial_stent':'Intracranial Stent'}
    device_results = []
    for dev_key, dev_name in devices.items():
        for val, label in [(0,'Not Used'),(1,'Used')]:
            sim_patient = base_patient.copy()
            sim_patient['Initial NIHSS'] = sim_nihss
            sim_patient['Onet_to_puncture_time'] = sim_time
            sim_patient[dev_key] = val
            result = predict_outcome(sim_patient)
            device_results.append({'Device': dev_name, 'Status': label, 'Probability': result['ensemble']})
    dev_df = pd.DataFrame(device_results)
    st.bar_chart(dev_df.pivot(index='Device', columns='Status', values='Probability'))
    st.markdown('<div class="section-title">Outcome Change by Onset-to-Puncture Time</div>', unsafe_allow_html=True)
    time_results = []
    for t in range(60, 721, 30):
        sim_patient = base_patient.copy()
        sim_patient['Initial NIHSS'] = sim_nihss
        sim_patient['Onet_to_puncture_time'] = t
        result = predict_outcome(sim_patient)
        time_results.append({'Time (min)': t, 'Good Outcome Probability': result['ensemble']})
    st.line_chart(pd.DataFrame(time_results).set_index('Time (min)'))
    st.caption("Shorter onset-to-puncture time is associated with higher probability of good functional outcome.")

st.markdown("---")
st.markdown('<div style="text-align: center; color: #9aa0a6; font-size: 0.85rem;">StrokAI v1.0 | KoNES Multi-center Thrombectomy Registry | Research Purpose Only - Not for Clinical Decision Making<br>Catholic University of Korea | <a href="https://github.com/metatron1324-cpu/thrombectomyai" target="_blank">GitHub</a></div>', unsafe_allow_html=True)
