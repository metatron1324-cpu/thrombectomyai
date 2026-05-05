import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ─── Page Config ───
st.set_page_config(
    page_title="StrokAI - Thrombectomy Outcome Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Load Models & Metadata ───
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

# ─── Prediction Function ───
def predict_outcome(patient_data):
    df = pd.DataFrame([patient_data])
    for col in FEATURES:
        if col not in df.columns:
            df[col] = MEDIANS.get(col, 0)
    df = df[FEATURES]
    
    rf_prob = rf_model.predict_proba(df)[:, 1][0]
    xgb_prob = xgb_model.predict_proba(df)[:, 1][0]
    ensemble_prob = (rf_prob + xgb_prob) / 2
    
    return {
        'ensemble': ensemble_prob,
        'random_forest': rf_prob,
        'xgboost': xgb_prob,
        'input_df': df
    }

# ─── Custom CSS ───
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700; 
        color: #1a73e8; margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem; color: #5f6368; margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem; border-radius: 12px; color: white; text-align: center;
    }
    .metric-good {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem; border-radius: 12px; color: white; text-align: center;
    }
    .metric-bad {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 1.5rem; border-radius: 12px; color: white; text-align: center;
    }
    .section-title {
        font-size: 1.3rem; font-weight: 600; color: #202124;
        border-left: 4px solid #1a73e8; padding-left: 12px; margin: 1.5rem 0 1rem;
    }
    .info-box {
        background: #e8f0fe; border-radius: 8px; padding: 1rem; 
        border-left: 4px solid #1a73e8; margin: 1rem 0;
    }
    div[data-testid="stSidebar"] { background: #f8f9fa; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ───
with st.sidebar:
    st.image("https://fonts.gstatic.com/s/i/productlogos/googleg/v6/24px.svg", width=30)
    st.markdown("## 🧠 StrokAI")
    st.markdown("Mechanical Thrombectomy\nOutcome Predictor")
    st.divider()
    
    page = st.radio(
        "Navigation",
        ["🏠 Home", "📋 Patient Input & Prediction", "🔄 Treatment Simulation"],
        label_visibility="collapsed"
    )
    
    st.divider()
    st.markdown("##### Model Performance")
    perf = metadata['model_performance']['Ensemble (RF+XGB)']
    st.metric("AUC", f"{perf['auc']:.3f}")
    st.metric("Accuracy", f"{perf['accuracy']:.1%}")
    st.metric("Precision", f"{perf['precision']:.1%}")
    
    st.divider()
    st.caption("Based on KoNES Multi-center\nThrombectomy Registry (n=469)")
    st.caption("v1.0 - Research Use Only")

# ═══════════════════════════════════════
# HOME PAGE
# ═══════════════════════════════════════
if page == "🏠 Home":
    st.markdown('<p class="main-header">🧠 StrokAI - Thrombectomy Outcome Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">급성 뇌경색 환자의 기계적 혈전 제거술 후 Functional Outcome을 예측하는 AI 기반 의사결정 지원 시스템</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>469</h2>
            <p>Training Patients</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>5</h2>
            <p>Multi-center Hospitals</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h2>{perf['auc']:.2f}</h2>
            <p>Ensemble AUC</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("")
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-title">App 소개</div>', unsafe_allow_html=True)
        st.markdown("""
        이 앱은 급성 뇌경색 (Acute Ischemic Stroke) 환자에서 Mechanical Thrombectomy 시행 후 
        퇴원시 functional outcome (mRS ≤ 2)을 예측합니다.
        
        한국 다기관 혈전 제거술 레지스트리 (KoNES) 데이터를 기반으로 
        Random Forest와 XGBoost Ensemble 모델을 학습하였습니다.
        """)
        
        st.markdown('<div class="section-title">사용 방법</div>', unsafe_allow_html=True)
        st.markdown("""
        1. 좌측 메뉴에서 "📋 Patient Input & Prediction" 선택
        2. 환자 기본 정보, 과거력, Lab, 시술 정보 입력
        3. "Predict Outcome" 버튼 클릭
        4. 예측 결과 및 주요 영향 변수 확인
        5. "🔄 Treatment Simulation"에서 시술 방법별 비교
        """)
    
    with c2:
        st.markdown('<div class="section-title">시술 방법 분류</div>', unsafe_allow_html=True)
        method_df = pd.DataFrame({
            'Code': ['CC', 'CS', 'SC', 'SS'],
            '1st Attempt': ['Contact Aspiration', 'Contact Aspiration', 'Stent Retrieval', 'Stent Retrieval'],
            '2nd Rescue': ['Contact Aspiration', 'Stent Retrieval', 'Contact Aspiration', 'Stent Retrieval']
        })
        st.dataframe(method_df, hide_index=True, use_container_width=True)
        
        st.markdown('<div class="section-title">주요 예측 변수 (Feature Importance)</div>', unsafe_allow_html=True)
        top_features = ['Initial NIHSS', 'Age', 'Smoking', 'HTN', 'Complications',
                       'Etiology (CE)', 'Onset-to-Puncture Time', 'HDL', 'PT_INR', 'CRP']
        for i, feat in enumerate(top_features, 1):
            bar_len = max(10, 100 - i*8)
            st.progress(bar_len/100, text=f"{i}. {feat}")

# ═══════════════════════════════════════
# PATIENT INPUT & PREDICTION
# ═══════════════════════════════════════
elif page == "📋 Patient Input & Prediction":
    st.markdown('<p class="main-header">📋 Patient Data Input</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">환자 정보를 입력하고 퇴원시 예후를 예측합니다</p>', unsafe_allow_html=True)
    
    # Initialize patient data dict
    patient = {}
    
    # ── Section 1: Basic Info ──
    st.markdown('<div class="section-title">1. Patient Demographics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        patient['sex'] = st.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x==1 else "Female")
    with c2:
        patient['age'] = st.number_input("Age (years)", min_value=18, max_value=100, value=68, step=1)
    with c3:
        patient['weight'] = st.number_input("Weight (kg)", min_value=30.0, max_value=150.0, value=65.0, step=0.5)
    with c4:
        patient['Initial NIHSS'] = st.number_input("Initial NIHSS", min_value=0, max_value=42, value=12, step=1)
    
    c1, c2 = st.columns(2)
    with c1:
        patient['SBP'] = st.number_input("SBP (mmHg)", min_value=60, max_value=250, value=140, step=1)
    with c2:
        patient['DBP'] = st.number_input("DBP (mmHg)", min_value=30, max_value=150, value=80, step=1)
    
    # ── Section 2: Past History ──
    st.markdown('<div class="section-title">2. Past Medical History</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        patient['HTN'] = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['DM'] = st.selectbox("Diabetes Mellitus", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    with c2:
        patient['Af'] = st.selectbox("Atrial Fibrillation", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['Dyslipidemia'] = st.selectbox("Dyslipidemia", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    with c3:
        patient['Ischemic stroke'] = st.selectbox("Previous Ischemic Stroke", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['Hemorrhagic stroke'] = st.selectbox("Previous Hemorrhagic Stroke", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    with c4:
        patient['Coronary disease'] = st.selectbox("Coronary Disease", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        patient['Smoking'] = st.selectbox("Smoking", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    
    # Etiology
    st.markdown('<div class="section-title">3. Stroke Etiology (TOAST Classification)</div>', unsafe_allow_html=True)
    etiology = st.selectbox("Etiology", 
        ["Large Artery Atherosclerosis (LAA)", "Cardioembolism (CE)", "Undetermined", "Other"])
    patient['etiology_LAA'] = 1 if "LAA" in etiology else 0
    patient['etiology_CE'] = 1 if "CE" in etiology else 0
    patient['etiology_Undeter'] = 1 if "Undetermined" in etiology else 0
    
    # Medication
    c1, c2, c3 = st.columns(3)
    with c1:
        patient['pre_anticoagulants'] = st.selectbox("Pre-admission Anticoagulants", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    with c2:
        patient['Pre-statin'] = st.selectbox("Pre-admission Statin", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    with c3:
        patient['Thrombolysis'] = st.selectbox("IV Thrombolysis (tPA)", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    
    # ── Section 3: Lab Findings ──
    st.markdown('<div class="section-title">4. Laboratory Findings</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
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
    
    # ── Section 4: Procedure Info ──
    st.markdown('<div class="section-title">5. Thrombectomy Procedure Information</div>', unsafe_allow_html=True)
    
    c1, c2 = st.columns(2)
    with c1:
        location = st.selectbox("Occlusion Location", ["Anterior Circulation", "Posterior Circulation"])
        patient['location_ant'] = 1 if "Anterior" in location else 0
        patient['location_post'] = 1 if "Posterior" in location else 0
    with c2:
        patient['Onet_to_puncture_time'] = st.number_input(
            "Onset-to-Puncture Time (min)", min_value=0, max_value=1440, value=240, step=10)
    
    c1, c2 = st.columns(2)
    with c1:
        method = st.selectbox("Thrombectomy Method", [
            "SS: Stent Retrieval + Stent Retrieval",
            "SC: Stent Retrieval + Contact Aspiration",
            "CS: Contact Aspiration + Stent Retrieval",
            "CC: Contact Aspiration + Contact Aspiration"
        ])
        method_code = method.split(":")[0].strip()
        for m in ['CC', 'CS', 'SC', 'SS']:
            patient[f'method_{m}'] = 1 if m == method_code else 0
    
    with c2:
        st.markdown("##### Additional Devices")
        patient['device_BGC'] = st.selectbox("Balloon Guiding Catheter (BGC)", [0, 1], 
            format_func=lambda x: "Used" if x==1 else "Not used")
        patient['device_Carotid_stent'] = st.selectbox("Carotid Stent", [0, 1],
            format_func=lambda x: "Used" if x==1 else "Not used")
        patient['device_Intracranial_stent'] = st.selectbox("Intracranial Stent", [0, 1],
            format_func=lambda x: "Used" if x==1 else "Not used")
    
    c1, c2 = st.columns(2)
    with c1:
        patient['Complications'] = st.selectbox("Procedural Complications", [0, 1],
            format_func=lambda x: "Yes" if x==1 else "No")
    with c2:
        patient['post_medications'] = st.selectbox("Post-procedure Medications", [0, 1],
            format_func=lambda x: "Yes" if x==1 else "No")
    
    # ── PREDICT BUTTON ──
    st.markdown("---")
    
    if st.button("🔮 Predict Outcome", type="primary", use_container_width=True):
        result = predict_outcome(patient)
        prob = result['ensemble']
        
        st.markdown("---")
        st.markdown('<div class="section-title">📊 Prediction Results</div>', unsafe_allow_html=True)
        
        # Main result
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            if prob >= 0.5:
                st.markdown(f"""
                <div class="metric-good">
                    <h1>{prob:.1%}</h1>
                    <h3>Good Functional Outcome Probability</h3>
                    <p>mRS ≤ 2 at Discharge</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-bad">
                    <h1>{prob:.1%}</h1>
                    <h3>Good Functional Outcome Probability</h3>
                    <p>mRS ≤ 2 at Discharge</p>
                </div>
                """, unsafe_allow_html=True)
        
        with c2:
            st.metric("Random Forest", f"{result['random_forest']:.1%}")
            st.metric("XGBoost", f"{result['xgboost']:.1%}")
        with c3:
            st.metric("Ensemble", f"{result['ensemble']:.1%}")
            prediction_label = "Good (mRS ≤ 2)" if prob >= 0.5 else "Poor (mRS > 2)"
            st.metric("Predicted Outcome", prediction_label)
        
        # Feature contribution (using XGBoost feature importance as proxy)
        st.markdown('<div class="section-title">📈 Key Contributing Factors</div>', unsafe_allow_html=True)
        
        importance = xgb_model.get_booster().get_score(importance_type='gain')
        imp_df = pd.DataFrame([
            {'Feature': k, 'Importance': v, 'Patient Value': float(result['input_df'][k].iloc[0]) if k in result['input_df'].columns else 0}
            for k, v in importance.items()
        ]).sort_values('Importance', ascending=False).head(15)
        
        st.bar_chart(imp_df.set_index('Feature')['Importance'])
        
        # Patient summary
        st.markdown('<div class="section-title">📋 Patient Summary</div>', unsafe_allow_html=True)
        summary = {
            'Age': f"{patient['age']} years",
            'Sex': 'Male' if patient['sex']==1 else 'Female',
            'Initial NIHSS': patient['Initial NIHSS'],
            'Location': location,
            'Method': method,
            'Onset-to-Puncture': f"{patient['Onet_to_puncture_time']} min",
            'IV tPA': 'Yes' if patient['Thrombolysis']==1 else 'No',
            'Complications': 'Yes' if patient['Complications']==1 else 'No'
        }
        st.json(summary)
        
        # Store in session for simulation
        st.session_state['last_patient'] = patient.copy()
        st.session_state['last_result'] = prob

# ═══════════════════════════════════════
# TREATMENT SIMULATION
# ═══════════════════════════════════════
elif page == "🔄 Treatment Simulation":
    st.markdown('<p class="main-header">🔄 Treatment Simulation</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">시술 방법을 변경했을 때 예후가 어떻게 달라지는지 비교합니다</p>', unsafe_allow_html=True)
    
    if 'last_patient' not in st.session_state:
        st.markdown("""
        <div class="info-box">
            먼저 "📋 Patient Input & Prediction" 페이지에서 환자 정보를 입력하고 예측을 수행해주세요.
            환자 데이터가 자동으로 이 페이지로 전달됩니다.
        </div>
        """, unsafe_allow_html=True)
        st.stop()
    
    base_patient = st.session_state['last_patient']
    
    st.markdown('<div class="section-title">기본 환자 정보 (변경 가능)</div>', unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns(3)
    with c1:
        sim_nihss = st.number_input("Initial NIHSS (Simulation)", value=int(base_patient['Initial NIHSS']), min_value=0, max_value=42)
    with c2:
        sim_time = st.number_input("Onset-to-Puncture Time (min)", value=int(base_patient['Onet_to_puncture_time']), min_value=0, max_value=1440, step=10)
    with c3:
        sim_tpa = st.selectbox("IV Thrombolysis", [0, 1], index=int(base_patient.get('Thrombolysis', 0)),
            format_func=lambda x: "Yes" if x==1 else "No")
    
    st.markdown('<div class="section-title">시술 방법별 예후 비교</div>', unsafe_allow_html=True)
    
    methods = {
        'SS': 'Stent Retrieval + Stent Retrieval',
        'SC': 'Stent Retrieval + Contact Aspiration', 
        'CS': 'Contact Aspiration + Stent Retrieval',
        'CC': 'Contact Aspiration + Contact Aspiration'
    }
    
    sim_results = []
    for code, desc in methods.items():
        sim_patient = base_patient.copy()
        sim_patient['Initial NIHSS'] = sim_nihss
        sim_patient['Onet_to_puncture_time'] = sim_time
        sim_patient['Thrombolysis'] = sim_tpa
        for m in ['CC', 'CS', 'SC', 'SS']:
            sim_patient[f'method_{m}'] = 1 if m == code else 0
        
        result = predict_outcome(sim_patient)
        sim_results.append({
            'Method': f"{code}: {desc}",
            'Good Outcome Probability': result['ensemble'],
            'RF Probability': result['random_forest'],
            'XGB Probability': result['xgboost']
        })
    
    sim_df = pd.DataFrame(sim_results)
    
    # Bar chart
    chart_df = sim_df[['Method', 'Good Outcome Probability']].set_index('Method')
    st.bar_chart(chart_df, horizontal=True)
    
    # Table
    sim_df['Good Outcome Probability'] = sim_df['Good Outcome Probability'].apply(lambda x: f"{x:.1%}")
    sim_df['RF Probability'] = sim_df['RF Probability'].apply(lambda x: f"{x:.1%}")
    sim_df['XGB Probability'] = sim_df['XGB Probability'].apply(lambda x: f"{x:.1%}")
    st.dataframe(sim_df, hide_index=True, use_container_width=True)
    
    # Device simulation
    st.markdown('<div class="section-title">Device 사용 여부별 비교</div>', unsafe_allow_html=True)
    
    device_results = []
    devices = {
        'device_BGC': 'Balloon Guiding Catheter',
        'device_Carotid_stent': 'Carotid Stent',
        'device_Intracranial_stent': 'Intracranial Stent'
    }
    
    for dev_key, dev_name in devices.items():
        for val, label in [(0, 'Not Used'), (1, 'Used')]:
            sim_patient = base_patient.copy()
            sim_patient['Initial NIHSS'] = sim_nihss
            sim_patient['Onet_to_puncture_time'] = sim_time
            sim_patient[dev_key] = val
            result = predict_outcome(sim_patient)
            device_results.append({
                'Device': dev_name,
                'Status': label,
                'Probability': result['ensemble']
            })
    
    dev_df = pd.DataFrame(device_results)
    dev_pivot = dev_df.pivot(index='Device', columns='Status', values='Probability')
    st.bar_chart(dev_pivot)
    
    # Time simulation
    st.markdown('<div class="section-title">Onset-to-Puncture Time에 따른 예후 변화</div>', unsafe_allow_html=True)
    
    time_results = []
    for t in range(60, 721, 30):
        sim_patient = base_patient.copy()
        sim_patient['Initial NIHSS'] = sim_nihss
        sim_patient['Onet_to_puncture_time'] = t
        result = predict_outcome(sim_patient)
        time_results.append({'Time (min)': t, 'Good Outcome Probability': result['ensemble']})
    
    time_df = pd.DataFrame(time_results).set_index('Time (min)')
    st.line_chart(time_df)
    st.caption("Onset-to-Puncture Time이 짧을수록 좋은 예후 확률이 높아지는 경향을 보입니다.")

# ─── Footer ───
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #9aa0a6; font-size: 0.85rem;">
    StrokAI v1.0 | Based on KoNES Multi-center Thrombectomy Registry | 
    For Research Purpose Only - Not for Clinical Decision Making<br>
    Developed by Ko et al. | Catholic University of Korea
</div>
""", unsafe_allow_html=True)
