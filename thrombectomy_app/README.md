# StrokAI - Thrombectomy Outcome Predictor

급성 뇌경색 환자의 Mechanical Thrombectomy 후 Functional Outcome 예측 앱

## 프로젝트 구조

```
thrombectomy_app/
├── app/
│   └── app.py                    # Streamlit main app
├── model/
│   ├── train_model.py            # Model training script
│   ├── rf_model.joblib           # Trained Random Forest model
│   ├── xgb_model.joblib          # Trained XGBoost model
│   └── model_metadata.json       # Feature names, performance metrics
├── .streamlit/
│   └── config.toml               # Streamlit theme & server config
├── Dockerfile                    # Google Cloud Run deployment
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 로컬 실행 방법

### 1. Python 환경 설정
```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

### 2. 앱 실행
```bash
streamlit run app/app.py
```
브라우저에서 http://localhost:8501 접속


## Google Cloud 배포 (무료 tier)

### 방법 A: Streamlit Community Cloud (가장 쉬움, 완전 무료)

1. GitHub repository 생성
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/YOUR_USERNAME/strokai-app.git
git push -u origin main
```

2. https://share.streamlit.io 접속 후 GitHub 계정 연동

3. "New app" 클릭:
   - Repository: your-username/strokai-app
   - Branch: main
   - Main file path: app/app.py

4. "Deploy" 클릭 -> 약 2-3분 후 자동 배포 완료
   - URL: https://your-app-name.streamlit.app
   - 무료, HTTPS 자동 적용, 모바일 브라우저 접근 가능


### 방법 B: Google Cloud Run (Google 기반, 월 200만 request 무료)

1. Google Cloud SDK 설치
```bash
# https://cloud.google.com/sdk/docs/install 에서 다운로드
gcloud init
gcloud auth login
```

2. 프로젝트 설정
```bash
gcloud projects create strokai-app --name="StrokAI"
gcloud config set project strokai-app

# Billing 활성화 (무료 tier 사용 위해 필요하지만 과금되지 않음)
# https://console.cloud.google.com/billing 에서 설정
```

3. Container Registry 및 Cloud Run 활성화
```bash
gcloud services enable containerregistry.googleapis.com
gcloud services enable run.googleapis.com
```

4. Docker 이미지 빌드 및 Push
```bash
gcloud builds submit --tag gcr.io/strokai-app/strokai
```

5. Cloud Run 배포
```bash
gcloud run deploy strokai \
  --image gcr.io/strokai-app/strokai \
  --platform managed \
  --region asia-northeast3 \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --max-instances 1
```

6. 배포 완료 후 URL 확인
```
Service URL: https://strokai-xxxxx-an.a.run.app
```

### 방법 C: Firebase Hosting + Cloud Functions (SPA 방식)

Firebase는 static hosting에 최적화되어 있어, Streamlit보다는
Flutter Web이나 React 앱 배포에 더 적합합니다.
추후 Flutter 앱으로 전환시 이 방법을 사용합니다.


## Google Cloud 무료 범위 정리

| Service               | Free Tier                        |
|-----------------------|----------------------------------|
| Cloud Run             | 월 200만 request, 360,000 GB-sec |
| Container Registry    | 0.5 GB storage                   |
| Cloud Build           | 월 120분 build time              |
| Firestore             | 1 GB storage, 50k reads/day      |
| Firebase Auth         | 무제한 (email/password)          |
| Streamlit Cloud       | 완전 무료 (public app)           |


## 향후 확장 계획

### Phase 2: Flutter Native App
- Flutter로 Android/iOS native app 개발
- Firebase Authentication 연동
- Cloud Firestore로 환자 데이터 실시간 공유
- Google Play Store 배포

### Phase 3: 주제 1 통합
- ASAR 전국민 registry 기반 일반 AIS 예후 예측 모델 추가
- R code -> Python 변환
- 두 모델 통합 workflow 구현

### Phase 4: 실시간 공유 시스템
- 응급구조사 -> 응급실 의사 -> 신경과 의사 데이터 공유
- Push notification
- 환자별 timeline view


## 기술 스택

- ML: XGBoost, Random Forest, SMOTE, SHAP
- Backend: Python, Streamlit
- Deployment: Google Cloud Run / Streamlit Cloud
- Data: KoNES Multi-center Thrombectomy Registry (n=469)


## 주의사항

이 앱은 연구 목적으로 개발되었으며, 실제 임상 의사결정에
단독으로 사용해서는 안 됩니다. 임상 판단은 항상 담당 의료진의
종합적인 평가를 기반으로 이루어져야 합니다.
