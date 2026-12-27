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

Proyek ini mengimplementasikan sistem prediksi kepuasan penumpang pesawat (*Airline Passenger Satisfaction*) menggunakan *machine learning* untuk mengklasifikasikan penumpang ke dalam dua kategori: **Satisfied** dan **Neutral or Dissatisfied**.

### 🎓 Academic Context
- **Course:** Pembelajaran Mesin — Semester 7
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Assignment (UAP)

---

## 📂 Dataset

- **Source:** [Kaggle — Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Total Records:** 103.904 baris (`train.csv`)
- **Total Features:** 25 kolom (22 fitur aktif setelah pembersihan)
- **Target Variable:** `satisfaction` (*Satisfied* / *Neutral or Dissatisfied*)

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
- Membangun pohon keputusan secara berurutan untuk memperbaiki kesalahan prediksi pohon sebelumnya.
- Sangat efektif menangani data tabular campuran tanpa memerlukan normalisasi yang ketat.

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
- **Preprocessing:** Normalisasi fitur menggunakan `StandardScaler`.
- **Optimizer:** Adam | **Activation:** ReLU (*hidden layers*).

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
- Melatih 100 pohon keputusan secara paralel (*bagging*) sehingga stabil dan tahan terhadap *overfitting*.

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

## 💻 Installation & Usage

```bash
git clone [https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git](https://github.com/selmapelu/UAP_Pembelajaran-Mesin.git)
cd UAP_Pembelajaran-Mesin
pip install -r requirements.txt
streamlit run app.py
```

Buka browser di **`http://localhost:8501`**, pilih model di sidebar (**XGBoost**, **MLP**, atau **Random Forest**), lalu isi parameter penerbangan untuk melihat prediksi.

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

## 📚 References & Acknowledgments

- [XGBoost Documentation](https://xgboost.readthedocs.io/) | [Scikit-Learn Docs](https://scikit-learn.org/stable/) | [Streamlit Docs](https://docs.streamlit.io/)
- Terima kasih kepada dosen pengampu dan asisten laboratorium mata kuliah **Pembelajaran Mesin — Universitas Muhammadiyah Malang**.