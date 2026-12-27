# AeroSense — Prediksi Kepuasan Penumpang Pesawat

Aplikasi web berbasis **Streamlit** untuk memprediksi tingkat kepuasan penumpang pesawat (*Airline Passenger Satisfaction*) menggunakan perbandingan dua model pada data tabular.

## Live Demo
* **Aplikasi Web:** *(Tempel link Streamlit Cloud kamu di sini setelah deploy)*

## Dataset
* **Nama Dataset:** Airline Passenger Satisfaction (`train.csv`)
* **Jumlah Data:** 103.904 baris, 25 kolom (22 fitur aktif)
* **Domain:** Transportasi (Data Tabular — Numerik & Kategorikal)
* **Target:** `satisfaction` (*Satisfied* / *Neutral or Dissatisfied*)

## Model yang Digunakan
1. **XGBoost Classifier** (*Gradient Boosted Decision Trees*)
2. **Feedforward Neural Network / MLP** (`MLPClassifier`, arsitektur 3 *hidden layer*: `128 → 64 → 32`, aktivasi `ReLU`, optimizer `Adam`)

##  Perbandingan Performa Model

| Metrik Evaluasi | XGBoost Classifier | Feedforward Neural Network (MLP) |
| :--- | :---: | :---: |
| **Akurasi** | **96.43%** | 96.03% |
| **F1-Score** | **95.82%** | 95.36% |

**Analisis Singkat:**  
Pada dataset tabular campuran (angka kontinu dan skala rating 0–5), **XGBoost** sedikit lebih unggul (+0.40% akurasi) dibanding **MLP** karena pohon keputusan berjenjang lebih efektif memisahkan batas aturan layanan secara tegas.

![Evaluasi Model](evaluasi_model.png)

## ✨ Fitur Utama
* **Simulasi & Prediksi Interaktif:** Input data penumpang dan layanan penerbangan dengan hasil prediksi *real-time*.
* **Pilihan Model:** Dapat beralih antara **XGBoost** dan **Feedforward Neural Network (MLP)**.
* **Performa & Evaluasi Model:** Menampilkan metrik perbandingan, *Confusion Matrix*, dan analisis performa.
* **Penjelasan Prediksi:** Menampilkan faktor-faktor utama yang memengaruhi hasil prediksi penumpang.

## 🚀 Cara Menjalankan Secara Lokal
1. Install library yang dibutuhkan:
   ```bash
   pip install -r requirements.txt