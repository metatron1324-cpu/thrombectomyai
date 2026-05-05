import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, recall_score, precision_score, 
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib
import json

# Load data
df = pd.read_csv("/mnt/user-data/uploads/AI0605.csv")
print(f"Original data shape: {df.shape}")
print(f"Target distribution:\n{df['good_mRS'].value_counts()}\n")

# Preprocessing
df_model = df.drop(columns=['no', 'good_outcome', 'mrs'], errors='ignore')

for col in df_model.columns:
    if df_model[col].dtype == 'object':
        try:
            df_model[col] = pd.to_numeric(df_model[col])
        except:
            df_model[col] = df_model[col].astype('category').cat.codes

for col in df_model.columns:
    if df_model[col].isnull().sum() > 0:
        if df_model[col].dtype in [np.float64, np.int64]:
            df_model[col] = df_model[col].fillna(df_model[col].median())
        else:
            df_model[col] = df_model[col].fillna(df_model[col].mode()[0])

# Features and target
X = df_model.drop(columns=['good_mRS'])
y = df_model['good_mRS']

feature_names = list(X.columns)
print(f"Feature count: {len(feature_names)}")
print(f"Features: {feature_names}\n")

# Split: 60% train, 20% val, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"Train target dist: {dict(y_train.value_counts())}")

# SMOTE for RF
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"After SMOTE: {dict(pd.Series(y_train_smote).value_counts())}\n")

# --- Model 1: Random Forest + SMOTE ---
rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
rf_model.fit(X_train_smote, y_train_smote)

# --- Model 2: XGBoost (No SMOTE) ---
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)

# --- Soft Voting Ensemble (RF + XGBoost) ---
rf_proba_test = rf_model.predict_proba(X_test)[:, 1]
xgb_proba_test = xgb_model.predict_proba(X_test)[:, 1]
ensemble_proba = (rf_proba_test + xgb_proba_test) / 2
ensemble_pred = (ensemble_proba >= 0.5).astype(int)

# Evaluate each model
print("=" * 50)
print("MODEL PERFORMANCE ON TEST SET")
print("=" * 50)

models = {
    "Random Forest + SMOTE": (rf_model.predict_proba(X_test)[:, 1], rf_model.predict(X_test)),
    "XGBoost": (xgb_proba_test, xgb_model.predict(X_test)),
    "Ensemble (RF+XGB)": (ensemble_proba, ensemble_pred)
}

results = {}
for name, (proba, pred) in models.items():
    acc = accuracy_score(y_test, pred)
    rec = recall_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, proba)
    cm = confusion_matrix(y_test, pred)
    
    results[name] = {"accuracy": acc, "recall": rec, "precision": prec, "f1": f1, "auc": auc}
    print(f"\n{name}:")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  AUC:       {auc:.4f}")
    print(f"  Confusion Matrix:\n  {cm}")

# XGBoost feature importance
importance = xgb_model.get_booster().get_score(importance_type='gain')
importance_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
print(f"\nXGBoost Feature Importance (top 15):")
for fname, score in importance_sorted[:15]:
    print(f"  {fname:30s} : {score:.4f}")

# Save models
joblib.dump(rf_model, '/home/claude/thrombectomy_app/model/rf_model.joblib')
joblib.dump(xgb_model, '/home/claude/thrombectomy_app/model/xgb_model.joblib')

# Save feature names and metadata
metadata = {
    "feature_names": feature_names,
    "target": "good_mRS",
    "target_description": "mRS <= 2 at discharge (1=good, 0=bad)",
    "model_performance": {k: {mk: round(mv, 4) for mk, mv in v.items()} for k, v in results.items()},
    "n_samples": len(df),
    "n_features": len(feature_names),
    "class_distribution": {"bad_outcome_0": int((y==0).sum()), "good_outcome_1": int((y==1).sum())},
    "method_encoding": {
        "method_CC": "Contact aspiration + Contact aspiration",
        "method_CS": "Contact aspiration + Stent retrieval",
        "method_SC": "Stent retrieval + Contact aspiration", 
        "method_SS": "Stent retrieval + Stent retrieval"
    },
    "median_values": {col: float(X[col].median()) for col in X.columns}
}

with open('/home/claude/thrombectomy_app/model/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("\nModels saved successfully!")
print(f"  rf_model.joblib")
print(f"  xgb_model.joblib")
print(f"  model_metadata.json")
