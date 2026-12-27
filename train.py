import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

# 1. Load Dataset
print("1. Memuat dataset...")
df = pd.read_csv("dataset/train.csv")

# Hapus kolom tidak penting (id dan index)
df = df.drop(columns=["Unnamed: 0", "id"], errors="ignore")

# Tangani nilai kosong (Arrival Delay) dengan median
df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(
    df["Arrival Delay in Minutes"].median()
)

# 2. Encoding Kolom Kategorikal menjadi Angka
cat_cols = ["Gender", "Customer Type", "Type of Travel", "Class"]
encoders = {}

for col in cat_cols:
  le = LabelEncoder()
  df[col] = le.fit_transform(df[col])
  encoders[col] = le

# Target: satisfied = 1, neutral or dissatisfied = 0
df["satisfaction"] = df["satisfaction"].map(
    {"satisfied": 1, "neutral or dissatisfied": 0}
)

# Pisahkan Fitur (X) dan Target (y)
X = df.drop(columns=["satisfaction"])
y = df["satisfaction"]
feature_names = X.columns.tolist()

# Split data 80% Training, 20% Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling untuk Neural Network (MLP)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 3. MODEL 1: XGBoost Classifier
# ---------------------------------------------------------
print("\n2. Melatih Model 1: XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
)
xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
acc_xgb = accuracy_score(y_test, y_pred_xgb)
f1_xgb = f1_score(y_test, y_pred_xgb)

print(f"   -> Akurasi XGBoost : {acc_xgb*100:.2f}%")
print(f"   -> F1-Score XGBoost: {f1_xgb*100:.2f}%")

# ---------------------------------------------------------
# 4. MODEL 2: Feedforward Neural Network (MLPClassifier)
# ---------------------------------------------------------
print("\n3. Melatih Model 2: Feedforward Neural Network (MLP)...")
fnn_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    max_iter=20,
    batch_size=128,
    random_state=42,
    verbose=True,
)
fnn_model.fit(X_train_scaled, y_train)

y_pred_fnn = fnn_model.predict(X_test_scaled)
acc_fnn = accuracy_score(y_test, y_pred_fnn)
f1_fnn = f1_score(y_test, y_pred_fnn)

print(f"\n   -> Akurasi FNN (MLP) : {acc_fnn*100:.2f}%")
print(f"   -> F1-Score FNN (MLP): {f1_fnn*100:.2f}%")

# ---------------------------------------------------------
# 5. MODEL 3: Random Forest Classifier
# ---------------------------------------------------------
print("\n4. Melatih Model 3: Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100, max_depth=20, random_state=42, n_jobs=-1
)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)

print(f"   -> Akurasi Random Forest : {acc_rf*100:.2f}%")
print(f"   -> F1-Score Random Forest: {f1_rf*100:.2f}%")

# ---------------------------------------------------------
# 6. Simpan Model & Artifacts untuk Web Streamlit
# ---------------------------------------------------------
print("\n5. Menyimpan model dan encoder...")
joblib.dump(xgb_model, "xgb_model.pkl")
joblib.dump(fnn_model, "fnn_model.pkl")
joblib.dump(rf_model, "rf_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(feature_names, "feature_names.pkl")

# ---------------------------------------------------------
# 7. Simpan Grafik Evaluasi untuk README & Laporan (3 Model)
# ---------------------------------------------------------
plt.figure(figsize=(15, 4.5))

plt.subplot(1, 3, 1)
sns.heatmap(
    confusion_matrix(y_test, y_pred_xgb), annot=True, fmt="d", cmap="Blues"
)
plt.title(
    f"Confusion Matrix XGBoost\n(Acc: {acc_xgb*100:.2f}%, F1:"
    f" {f1_xgb*100:.2f}%)"
)
plt.xlabel("Prediksi")
plt.ylabel("Aktual")

plt.subplot(1, 3, 2)
sns.heatmap(
    confusion_matrix(y_test, y_pred_fnn), annot=True, fmt="d", cmap="Greens"
)
plt.title(
    f"Confusion Matrix FNN (MLP)\n(Acc: {acc_fnn*100:.2f}%, F1:"
    f" {f1_fnn*100:.2f}%)"
)
plt.xlabel("Prediksi")
plt.ylabel("Aktual")

plt.subplot(1, 3, 3)
sns.heatmap(
    confusion_matrix(y_test, y_pred_rf), annot=True, fmt="d", cmap="Oranges"
)
plt.title(
    f"Confusion Matrix Random Forest\n(Acc: {acc_rf*100:.2f}%, F1:"
    f" {f1_rf*100:.2f}%)"
)
plt.xlabel("Prediksi")
plt.ylabel("Aktual")

plt.tight_layout()
plt.savefig("evaluasi_model.png", dpi=300)

print(
    "\nSELESAI! Semua file model (termasuk rf_model.pkl) dan evaluasi_model.png"
    " sudah tersimpan di folder UAP_ML."
)