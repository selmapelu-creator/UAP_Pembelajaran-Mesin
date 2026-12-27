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

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Acknowledgments](#-acknowledgments)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

Proyek ini mengimplementasikan sistem prediksi kepuasan penumpang pesawat (*Airline Passenger Satisfaction*) menggunakan *machine learning* untuk mengklasifikasikan penumpang ke dalam dua kategori: **Satisfied** dan **Neutral or Dissatisfied**. Sistem membandingkan **tiga arsitektur model berbeda** (**XGBoost Classifier**, **Feedforward Neural Network / MLP**, dan **Random Forest Classifier**) untuk menentukan model terbaik pada data tabular.

### 🎓 Academic Context
- **Course:** Pembelajaran Mesin — Semester 7
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Assignment (UAP)

### ✨ Project Highlights
- Perbandingan 3 arsitektur model berbeda (*Gradient Boosting*, *Neural Network*, dan *Bagging Tree*)
- Akurasi tinggi mencapai **96.43%** pada 20.781 data uji
- Antarmuka web interaktif berbasis **Streamlit** dengan preset skenario armada pesawat
- Prediksi *real-time* lengkap dengan distribusi probabilitas dan profil skor layanan
- Visualisasi evaluasi komprehensif menggunakan 3 *Confusion Matrix*

---

## 📂 Dataset

### Dataset Information
- **Source:** [Kaggle — Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Total Records:** 103.904 baris (`train.csv`)
- **Total Features:** 25 kolom (22 fitur aktif setelah pembersihan kolom ID/kosong)
- **Data Type:** Data Tabular (Numerik kontinu, skala rating 0–5, dan kategorikal)
- **Target Variable:** `satisfaction` (*Satisfied* / *Neutral or Dissatisfied*)

### Class Distribution

| Kelas Target | Label | Proporsi Data |
| :--- | :---: | :---: |
| **Neutral or Dissatisfied** | `0` | ~56.7% |
| **Satisfied** | `1` | ~43.3% |

### Class Imbalance Handling
Distribusi kedua kelas pada dataset cukup seimbang (~56.7% berbanding ~43.3%), sehingga tidak diperlukan teknik *oversampling* seperti SMOTE. Evaluasi tetap menggunakan kombinasi **Accuracy** dan **F1-Score** untuk memastikan performa model adil pada kedua kelas.

---

## 🧠 Models Architecture

### 1. XGBoost Classifier (*Extreme Gradient Boosting*)
```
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
```
- **Key Features:**
  - Membangun pohon keputusan (*decision tree*) secara berurutan untuk memperbaiki kesalahan prediksi pohon sebelumnya.
  - Sangat efektif menangani data tabular campuran (numerik dan skala rating kategorikal) tanpa memerlukan normalisasi yang ketat.
- **Training Configuration:**
  - **Estimators:** 150 pohon keputusan berjenjang
  - **Preprocessing:** `LabelEncoder` untuk fitur kategorikal (`Gender`, `Customer Type`, `Type of Travel`, `Class`)

### 2. Feedforward Neural Network / MLP (`MLPClassifier`)
```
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
```
- **Key Features:**
  - Mampu mempelajari pola non-linear yang kompleks antar fitur rating layanan dan profil penumpang.
- **Training Configuration:**
  - **Preprocessing:** Wajib normalisasi fitur menggunakan `StandardScaler`
  - **Hidden Layers:** `(128, 64, 32)` neuron
  - **Optimizer:** Adam | **Activation:** ReLU | **Max Iterations:** 20

### 3. Random Forest Classifier (*Bagging Ensemble*)
```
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
```
- **Key Features:**
  - Melatih 100 pohon keputusan secara paralel (*bootstrap aggregating / bagging*).
  - Keputusan akhir ditentukan dari rata-rata probabilitas seluruh pohon sehingga stabil dan tahan terhadap *overfitting*.
- **Training Configuration:**
  - **Estimators:** 100 pohon keputusan paralel (`max_depth=20`)
  - **Preprocessing:** `LabelEncoder` untuk fitur kategorikal

---

## 📈 Performance Comparison

### Overall Accuracy Comparison

| Model | Accuracy | F1-Score | Best Strength |
| :--- | :---: | :---: | :--- |
| **XGBoost Classifier** | **96.43%** | **95.82%** | Akurasi tertinggi & sangat efektif untuk data tabular |
| **Random Forest Classifier** | 96.25% | 95.62% | Stabil, paralel, dan tahan terhadap *overfitting* |
| **MLP (Feedforward NN)** | 96.03% | 95.36% | Baik menangkap hubungan non-linear antar fitur |

### Evaluation Visualization

![Evaluasi Model](evaluasi_model.png)

### Comprehensive Model Comparison

| Model | ✅ Strengths | ⚠️ Weaknesses | 💡 Best Use Case |
| :--- | :--- | :--- | :--- |
| **XGBoost Classifier** | • Akurasi tertinggi (96.43%)<br>• Tidak terlalu sensitif terhadap skala fitur<br>• Sangat akurat pada batas aturan layanan | • Kurang optimal untuk data citra/teks mentah | Sistem produksi untuk prediksi data tabular penerbangan |
| **Random Forest Classifier** | • Stabil & tahan *overfitting*<br>• Mudah diinterpretasi (*feature importance*) | • Ukuran file model (`.pkl`) cenderung lebih besar | Prediksi tabular yang membutuhkan kestabilan tinggi |
| **MLP (Neural Network)** | • Mampu mempelajari pola non-linear kompleks<br>• Arsitektur fleksibel | • Wajib normalisasi fitur (`StandardScaler`)<br>• Sedikit di bawah model berbasis pohon | Eksperimen *deep learning* & perbandingan arsitektur |

---

## 🚀 Key Features

- **Real-Time Prediction:** Simulasi input data profil dan rating layanan penumpang untuk langsung melihat hasil prediksi (*Satisfied* / *Neutral or Dissatisfied*).
- **Aircraft Preset Scenarios:** Pilihan preset armada pesawat (*Boeing 777-300ER*, *Airbus A320*, *ATR 72-600*, atau *Custom*) untuk pengisian cepat.
- **Model Switching:** Memilih dan membandingkan hasil prediksi antara **XGBoost**, **MLP**, dan **Random Forest**.
- **Model Evaluation Dashboard:** Menampilkan metrik perbandingan akurasi, F1-score, grafik *Confusion Matrix* 3 model, dan 10 fitur paling berpengaruh (*Feature Importance*).

---

## 💻 Installation

### Prerequisites
- Python 3.9 atau lebih baru
- `pip` package manager

### Step 1: Clone Repository
```bash
git clone [https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git](https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git)
cd UAP_Pembelajaran-Mesin
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run Training (Opsional)
```bash
python train.py
```

---

## 🖥️ Usage

### Running Locally
```bash
streamlit run app.py
```
Aplikasi akan terbuka di browser pada alamat **`http://localhost:8501`**.

### Using the Dashboard
1. **Pilih Model:** Buka sidebar dan pilih **XGBoost Classifier**, **Feedforward Neural Network (MLP)**, atau **Random Forest Classifier**.
2. **Simulasi & Analisis Pesawat:** Pilih preset armada pesawat (atau *Custom*), sesuaikan data demografi dan rating layanan (0–5), lalu klik **Jalankan Analisis & Prediksi Model**.
3. **Performa & Evaluasi Model:** Pindah ke halaman kedua di sidebar untuk melihat ringkasan akurasi ketiga model, *Confusion Matrix*, dan 10 fitur paling berpengaruh.

---

## 🔗 Live Demo

- **Web Application (Streamlit Cloud):** `[TEMPEL LINK STREAMLIT CLOUD DI SINI]`
- **GitHub Repository:** https://github.com/selmapelu/UAP_Pembelajaran-Mesin

---

## 📂 Project Structure

```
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
```

---

## 🛠️ Technologies Used

- **Machine Learning Framework:** `XGBoost`, `Scikit-Learn`
- **Web Framework:** `Streamlit`
- **Data Processing:** `Pandas`, `NumPy`, `Joblib`
- **Visualization:** `Matplotlib`, `Seaborn`

---

## 🔮 Future Improvements

- Menambahkan penjelasan prediksi per penumpang menggunakan **SHAP**.
- Menambahkan fitur **Batch Prediction** (upload file CSV untuk memprediksi banyak penumpang sekaligus).
- Melakukan *hyperparameter tuning* lanjutan untuk meningkatkan skor F1 ketiga model lebih jauh.

---

## 📚 References

### Dataset
- Klein, T. J. (2020). *Airline Passenger Satisfaction Dataset*. Kaggle. [Link](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)

### Model Architectures
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*. Nature, 323(6088), 533–536.

### Tools & Frameworks
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. [Link](https://scikit-learn.org/stable/)
- Streamlit Inc. (2024). *Streamlit Documentation*. [Link](https://docs.streamlit.io/)
---

## 🙏 Acknowledgments

Terima kasih kepada dosen pengampu dan asisten laboratorium mata kuliah **Pembelajaran Mesin — Universitas Muhammadiyah Malang** atas bimbingan selama pelaksanaan proyek UAP ini.

---

## 📊 Quick Stats

| Metric | Value |
| :--- | :--- |
| 🎯 **Best Accuracy** | 96.43% (XGBoost) |
| 🏆 **Best F1-Score** | 95.82% (XGBoost) |
| 📦 **Models Trained** | 3 (XGBoost, Random Forest, MLP) |
| 📂 **Dataset Size** | 103.904 baris (22 fitur aktif) |
| 🧪 **Test Data** | 20.781 baris (20%) |