<div align="center">

# AeroSense: Airline Passenger Satisfaction Prediction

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

## Table of Contents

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

##  Overview

Proyek ini mengimplementasikan sistem prediksi kepuasan penumpang pesawat (*Airline Passenger Satisfaction*) menggunakan pendekatan *machine learning* untuk mengklasifikasikan penumpang ke dalam dua kategori: **Satisfied** dan **Neutral or Dissatisfied**. Sistem membandingkan **tiga arsitektur model berbeda** (**XGBoost Classifier**, **Feedforward Neural Network / MLP**, dan **Random Forest Classifier**) untuk menentukan model terbaik pada data tabular.

###  Academic Context
- **Course:** Pembelajaran Mesin — Semester 7
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Assignment (UAP)

###  Project Highlights
-  Perbandingan 3 model berbeda arsitektur (*Gradient Boosting*, *Neural Network*, dan *Bagging Tree*)
-  Akurasi tinggi mencapai **96.43%** pada data uji
-  Antarmuka web interaktif berbasis **Streamlit**
-  Prediksi *real-time* berdasarkan input profil & rating layanan penumpang
-  Visualisasi performa dan evaluasi model secara komprehensif (3 *Confusion Matrix*)

---

##  Dataset

### Dataset Information
- **Source:** [Kaggle — Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Total Records:** 103.904 baris penumpang (`train.csv`)
- **Total Features:** 25 kolom (22 fitur aktif setelah pembersihan)
- **Data Type:** Data Tabular (Numerik kontinu, skala rating 0–5, dan kategorikal)
- **Target Variable:** `satisfaction` (*Satisfied* / *Neutral or Dissatisfied*)

### Key Feature Groups
- **Profil Penumpang:** `Gender`, `Customer Type`, `Age`, `Type of Travel`, `Class`
- **Data Penerbangan:** `Flight Distance`, `Departure Delay in Minutes`, `Arrival Delay in Minutes`
- **Rating Layanan (0–5):** `Inflight wifi service`, `Online boarding`, `Seat comfort`, `Inflight entertainment`, `Cleanliness`, `Baggage handling`, dll.

---

##  Models Architecture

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

  Key Features:
Membangun pohon keputusan (decision tree) secara berurutan untuk memperbaiki kesalahan prediksi pohon sebelumnya.
Sangat efektif menangani data tabular campuran (numerik dan skala rating kategorikal) tanpa memerlukan normalisasi yang ketat.

## 2. Feedforward Neural Network / MLP (MLPClassifier)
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

Training Configuration:
Preprocessing: Normalisasi fitur menggunakan StandardScaler
Optimizer: Adam
Activation Function: ReLU (hidden layers)

##3. Random Forest Classifier (Bagging Ensemble)
Input Features (22 tabular features)
          │
          ▼
  Parallel Decision Trees (100 trees, max_depth=20)
  ├── Tree 1  → Vote 1
  ├── Tree 2  → Vote 2
  └── Tree 100 → Vote 100
          │
          ▼
  Majority Voting / Average Probability → Prediction

  Key Features:
Melatih 100 pohon keputusan secara paralel menggunakan sampel data acak (bootstrap aggregating / bagging).
Keputusan akhir ditentukan dari rata-rata probabilitas seluruh pohon sehingga stabil dan tahan terhadap overfitting.

## 📈 Performance Comparison

## Overall Accuracy Comparison

| Model | Accuracy | F1-Score | Best Strength |
| :--- | :---: | :---: | :--- |
| **XGBoost Classifier** | **96.43%** | **95.82%** | Akurasi tertinggi & sangat efektif untuk data tabular |
| **Random Forest Classifier** | 96.25% | 95.62% | Stabil, paralel, dan tahan terhadap *overfitting* |
| **MLP (Feedforward NN)** | 96.03% | 95.36% | Baik menangkap hubungan non-linear antar fitur |

##Evaluation Visualization

### Comprehensive Model Comparison

| Model | ✅ Strengths | ⚠️ Weaknesses | 💡 Best Use Case |
| :--- | :--- | :--- | :--- |
| **XGBoost Classifier** | • Akurasi tertinggi (96.43%)<br>• Tidak terlalu sensitif terhadap skala fitur<br>• Sangat akurat pada batas aturan layanan | • Kurang optimal untuk data citra/teks mentah | Sistem produksi untuk prediksi data tabular penerbangan |
| **Random Forest Classifier** | • Stabil & tahan *overfitting*<br>• Mudah diinterpretasi (*feature importance*) | • Ukuran file model (`.pkl`) cenderung lebih besar | Prediksi tabular yang membutuhkan kestabilan tinggi |
| **MLP (Neural Network)** | • Mampu mempelajari pola non-linear kompleks<br>• Arsitektur fleksibel | • Wajib normalisasi fitur (`StandardScaler`)<br>• Sedikit di bawah model berbasis pohon | Eksperimen *deep learning* & perbandingan arsitektur |

##Key Features
Real-Time Prediction: Simulasi input data profil dan rating layanan penumpang untuk langsung melihat hasil prediksi (Satisfied / Neutral or Dissatisfied).

Model Switching: Pengguna dapat memilih dan membandingkan hasil prediksi antara XGBoost, MLP, dan Random Forest.

Model Evaluation: Menampilkan metrik perbandingan akurasi, F1-score, dan grafik evaluasi 3 model sekaligus.

Feature Insights: Menampilkan fitur-fitur layanan yang paling berpengaruh terhadap kepuasan penumpang.

##Installation
Prerequisites
Python 3.9 atau lebih baru

pip package manager

##Step 1: Clone Repository
git clone [https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git](https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git)
cd UAP_Pembelajaran-Mesin

##Step 2: Install Dependencies
pip install -r requirements.txt

##Step 3: Run the Application
streamlit run app.py

##Live Demo
Web Application (Streamlit Cloud): [TEMPEL LINK STREAMLIT CLOUD DI SINI]

GitHub Repository: https://github.com/selmapelu/UAP_Pembelajaran-Mesin

##Project Structure
UAP_Pembelajaran-Mesin/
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

## Technologies Used
Machine Learning: XGBoost, Scikit-Learn
Web Framework: Streamlit
Data Processing: Pandas, NumPy, Joblib
Visualization: Matplotlib, Seaborn

##Future Improvements
Menambahkan penjelasan prediksi per penumpang menggunakan SHAP.

Menambahkan fitur Batch Prediction (upload file CSV untuk memprediksi banyak penumpang sekaligus).

Melakukan hyperparameter tuning lanjutan untuk meningkatkan skor F1 ketiga model lebih jauh.