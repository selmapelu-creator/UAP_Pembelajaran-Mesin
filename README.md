<div align="center">

# ✈️ AeroSense: Airline Passenger Satisfaction Prediction

### Machine Learning-Based Passenger Satisfaction Classification

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-MLP%20%26%20RF-F7931E?style=for-the-badge&logo=scikit-learn)

![Accuracy](https://img.shields.io/badge/Best_Accuracy-96.43%25-brightgreen?style=flat-square)
![Models](https://img.shields.io/badge/Models-3-blue?style=flat-square)
![Dataset](https://img.shields.io/badge/Rows-103.904-purple?style=flat-square)

</div>

---

## 📑 Table of Contents

- [Quick Stats](#-quick-stats)
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)

---

## 📊 Quick Stats

| Metric | Value |
| :--- | :--- |
| 🎯 **Best Accuracy** | 96.43% (XGBoost) |
| 🏆 **Best F1-Score** | 95.82% (XGBoost) |
| 📦 **Models Trained** | 3 (XGBoost, Random Forest, MLP) |
| 📂 **Dataset Size** | 103.904 baris (22 fitur aktif) |
| 🧪 **Test Data** | 20.781 baris (20%) |

---

## 🎯 Overview

Proyek ini mengimplementasikan sistem prediksi kepuasan penumpang pesawat (*Airline Passenger Satisfaction*) menggunakan *machine learning* untuk mengklasifikasikan penumpang ke dalam dua kategori: **Satisfied** dan **Neutral or Dissatisfied**. Sistem membandingkan **tiga arsitektur model**: **XGBoost Classifier**, **Random Forest Classifier**, dan **Feedforward Neural Network (MLP)**.

### 🎓 Academic Context
- **Course:** Pembelajaran Mesin — Semester 7
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Assignment (UAP)

---

## 📂 Dataset

- **Source:** [Kaggle — Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Total Records:** 103.904 baris (`train.csv`)
- **Total Features:** 25 kolom (22 fitur aktif setelah pembersihan)
- **Data Type:** Data Tabular (Numerik kontinu, skala rating 0–5, dan kategorikal)
- **Target Variable:** `satisfaction` (*Satisfied* / *Neutral or Dissatisfied*)

---

## 🧠 Models Architecture

### 1. XGBoost Classifier (*Extreme Gradient Boosting*)
```text
Input Features (22 tabular features)
          │
          ▼
  Tree Ensemble (Gradient Boosting - 150 trees)
  ├── Tree 1  → Residual Error 1
  ├── Tree 2  → Residual Error 2
  └── Tree N  → Final Weighted Sum
          │
          ▼
  Sigmoid → Probability [0, 1] → Prediction
  Membangun pohon keputusan (decision tree) secara berurutan untuk memperbaiki kesalahan prediksi pohon sebelumnya.

Sangat efektif menangani data tabular campuran tanpa memerlukan normalisasi yang ketat.

2. Feedforward Neural Network / MLP (MLPClassifier)
Input Layer (22 scaled features)
          │
          ▼
Dense(128, activation='relu')
          │
          ▼
Dense(64, activation='relu')
          │
          ▼
Dense(32, activation='relu')
          │
          ▼
Output Layer (Sigmoid) → Prediction
Preprocessing: Normalisasi fitur menggunakan StandardScaler

Optimizer: Adam | Activation Function: ReLU (hidden layers)

3. Random Forest Classifier (Bagging Ensemble)
Input Features (22 tabular features)
          │
          ▼
  Parallel Decision Trees (100 trees, max_depth=20)
  ├── Tree 1   → Vote 1
  ├── Tree 2   → Vote 2
  └── Tree 100 → Vote 100
          │
          ▼
  Majority Voting / Average Probability → Prediction
  Melatih 100 pohon keputusan secara paralel menggunakan bootstrap aggregating (bagging) sehingga stabil dan tahan terhadap overfitting.

  📈 Performance ComparisonOverall Accuracy ComparisonModelAccuracyF1-ScoreBest StrengthXGBoost Classifier96.43%95.82%Akurasi tertinggi & sangat efektif untuk data tabularRandom Forest Classifier96.25%95.62%Stabil, paralel, dan tahan terhadap overfittingMLP (Feedforward NN)96.03%95.36%Baik menangkap hubungan non-linear antar fitur
  Evaluation VisualizationComprehensive Model ComparisonStrengths & WeaknessesModel✅ Strengths⚠️ Weaknesses💡 Best Use CaseXGBoost Classifier• Akurasi tertinggi (96.43%)• Tidak terlalu sensitif terhadap skala fitur• Sangat akurat pada batas aturan layanan• Kurang optimal untuk data citra/teks mentahSistem produksi untuk prediksi data tabular penerbanganRandom Forest Classifier• Stabil & tahan overfitting• Mudah diinterpretasi (feature importance)• Ukuran file model (.pkl) cenderung lebih besarPrediksi tabular yang membutuhkan kestabilan tinggiMLP (Neural Network)• Mampu mempelajari pola non-linear kompleks• Arsitektur fleksibel• Wajib normalisasi fitur (StandardScaler)• Sedikit di bawah model berbasis pohonEksperimen deep learning & perbandingan arsitektur🚀 Key FeaturesReal-Time Prediction: Simulasi input data profil dan rating layanan penumpang untuk melihat prediksi (Satisfied / Neutral or Dissatisfied).Model Switching: Memilih dan membandingkan hasil prediksi antara XGBoost, MLP, dan Random Forest.Model Evaluation: Menampilkan metrik perbandingan akurasi, F1-score, dan grafik evaluasi 3 model.Feature Insights: Menampilkan fitur-fitur layanan yang paling berpengaruh terhadap kepuasan penumpang.💻 InstallationStep 1: Clone RepositoryBashgit clone [https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git](https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git)
cd UAP_Pembelajaran-Mesin
Step 2: Install DependenciesBashpip install -r requirements.txt
Step 3: Run the ApplicationBashstreamlit run app.py
Buka browser dan akses alamat http://localhost:8501.🔗 Live DemoWeb Application (Streamlit Cloud): [TEMPEL LINK STREAMLIT CLOUD DI SINI]GitHub Repository: https://github.com/selmapelu/UAP_Pembelajaran-Mesin📂 Project StructureUAP_Pembelajaran-Mesin/
├── app.py                   # Aplikasi utama Streamlit (3 Model)
├── train.py                 # Skrip training & evaluasi 3 model
├── requirements.txt         # Daftar dependensi Python
├── README.md                # Dokumentasi proyek
├── evaluasi_model.png       # Grafik Confusion Matrix 3 model
├── xgb_model.pkl            # Model XGBoost terlatih
├── fnn_model.pkl            # Model MLP (Neural Network) terlatih
├── rf_model.pkl             # Model Random Forest terlatih
├── scaler.pkl               # StandardScaler untuk preprocessing
├── encoders.pkl             # LabelEncoder untuk fitur kategorikal
└── feature_names.pkl        # Daftar urutan fitur model
🛠️ Technologies UsedMachine Learning: XGBoost, Scikit-LearnWeb Framework: StreamlitData Processing: Pandas, NumPy, JoblibVisualization: Matplotlib, Seaborn🔮 Future ImprovementsMenambahkan penjelasan prediksi per penumpang menggunakan SHAP.Menambahkan fitur Batch Prediction (upload file CSV).Melakukan hyperparameter tuning lanjutan untuk meningkatkan skor F1 ketiga model.