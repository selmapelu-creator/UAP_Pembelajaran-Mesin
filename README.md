<div align="center">

# ✈️ AeroSense: Airline Passenger Satisfaction Prediction

### Machine Learning-Based Passenger Satisfaction Classification

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-MLP-F7931E?style=for-the-badge&logo=scikit-learn)

![Accuracy](https://img.shields.io/badge/Best_Accuracy-96.43%25-brightgreen?style=flat-square)
![Models](https://img.shields.io/badge/Models-2-blue?style=flat-square)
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
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)

---

## 🎯 Overview

Proyek ini mengimplementasikan sistem prediksi kepuasan penumpang pesawat (_Airline Passenger Satisfaction_) menggunakan teknik _machine learning_ untuk mengklasifikasikan penumpang ke dalam dua kategori: **Satisfied** dan **Neutral or Dissatisfied**. Sistem membandingkan dua arsitektur model berbeda (**XGBoost Classifier** dan **Feedforward Neural Network / MLP**) untuk menentukan model terbaik pada data tabular.

### 🎓 Academic Context

- **Course:** Pembelajaran Mesin — Semester 7
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Assignment (UAP)

### ✨ Project Highlights

- ✅ Perbandingan dua model berbeda arsitektur (_Tree-Based_ vs _Neural Network_)
- ✅ Akurasi tinggi mencapai **96.43%** pada data uji
- ✅ Antarmuka web interaktif berbasis **Streamlit**
- ✅ Prediksi _real-time_ berdasarkan input profil & rating layanan penumpang
- ✅ Visualisasi performa dan evaluasi model secara komprehensif

---

## 📊 Dataset

## 📊 Dataset

### Dataset Information

- **Source:** [Kaggle — Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Total Records:** 103.904 baris penumpang (`train.csv`)
- **Total Features:** 25 kolom (22 fitur aktif setelah pembersihan)
- **Data Type:** Data Tabular (Numerik kontinu, skala rating 0–5, dan kategorikal)
- **Target Variable:** `satisfaction` (_Satisfied_ / _Neutral or Dissatisfied_)

### Key Feature Groups

- **Profil Penumpang:** `Gender`, `Customer Type`, `Age`, `Type of Travel`, `Class`
- **Data Penerbangan:** `Flight Distance`, `Departure Delay in Minutes`, `Arrival Delay in Minutes`
- **Rating Layanan (0–5):** `Inflight wifi service`, `Online boarding`, `Seat comfort`, `Inflight entertainment`, `Cleanliness`, `Baggage handling`, dll.

---

## 🧠 Models Architecture

### 1. XGBoost Classifier (_Extreme Gradient Boosting_)

```text
Input Features (22 tabular features)
          │
          ▼
  Tree Ensemble (Gradient Boosting)
  ├── Tree 1  → Residual Error 1
  ├── Tree 2  → Residual Error 2
  └── Tree N  → Final Weighted Sum
          │
          ▼
  Sigmoid → Probability [0, 1] → Prediction
```
