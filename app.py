import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Konfigurasi Halaman
# ---------------------------------------------------------
st.set_page_config(
    page_title="AeroSense | Flight Satisfaction Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Custom CSS: High-Contrast Dark/Aviation Theme + Animations
# ---------------------------------------------------------
st.markdown(
    """
<style>
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(16px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseBorder {
        0% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.45); }
        70% { box-shadow: 0 0 0 10px rgba(56, 189, 248, 0); }
        100% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0); }
    }

    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
        font-family: 'Inter', 'Segoe UI', Roboto, sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #060A14;
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3, 
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #F1F5F9 !important;
    }

    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0EA5E9 100%);
        border: 1px solid #38BDF8;
        border-radius: 10px;
        padding: 1.75rem 2.2rem;
        margin-bottom: 1.5rem;
        animation: fadeInUp 0.6s ease-out;
    }
    .hero-tag {
        display: inline-block;
        background-color: rgba(15, 23, 42, 0.7);
        color: #38BDF8;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        border: 1px solid #38BDF8;
        margin-bottom: 0.6rem;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }

    /* Section Header */
    .sec-title {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #38BDF8;
        border-bottom: 2px solid #1E293B;
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }

    /* Aircraft Card */
    .aircraft-card {
        background-color: #111827;
        border: 1px solid #334155;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 1rem;
        animation: fadeInUp 0.5s ease-out;
    }

    /* Result Cards */
    .res-win {
        background: linear-gradient(135deg, #064E3B 0%, #065F46 100%);
        border: 2px solid #10B981;
        border-radius: 10px;
        padding: 1.5rem;
        color: #ECFDF5;
        animation: fadeInUp 0.6s ease-out, pulseBorder 2.5s infinite;
    }
    .res-loss {
        background: linear-gradient(135deg, #7F1D1D 0%, #991B1B 100%);
        border: 2px solid #F87171;
        border-radius: 10px;
        padding: 1.5rem;
        color: #FEF2F2;
        animation: fadeInUp 0.6s ease-out;
    }
    .res-badge {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        opacity: 0.9;
    }
    .res-big {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0.25rem 0;
    }

    /* Explanation Box */
    .explain-box {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-left: 5px solid #F59E0B;
        border-radius: 8px;
        padding: 1.25rem 1.5rem;
        margin-top: 1rem;
        animation: fadeInUp 0.8s ease-out;
    }
    .explain-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #FBBF24;
        margin-bottom: 0.5rem;
    }

    /* KPI Box */
    .kpi-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-top: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 1.1rem 1.25rem;
        animation: fadeInUp 0.5s ease-out;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #94A3B8;
        letter-spacing: 0.06em;
    }
    .kpi-num {
        font-size: 1.55rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 0.2rem;
    }

    /* Input Labels Override */
    label, .stMarkdown p {
        color: #CBD5E1;
    }

    /* Primary Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284C7 0%, #2563EB 100%);
        color: #FFFFFF;
        border: 1px solid #38BDF8;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(14, 165, 233, 0.45);
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Load Model & Artifacts
# ---------------------------------------------------------
@st.cache_resource
def load_assets():
    xgb_model = joblib.load('xgb_model.pkl')
    fnn_model = joblib.load('fnn_model.pkl')
    rf_model = joblib.load('rf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoders = joblib.load('encoders.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return xgb_model, fnn_model, rf_model, scaler, encoders, feature_names


xgb_model, fnn_model, rf_model, scaler, encoders, feature_names = load_assets()

# ---------------------------------------------------------
# Preset Armada / Tipe Pesawat
# ---------------------------------------------------------
AIRCRAFT_PRESETS = {
    'Custom / Manual': {
        'desc': (
            'Atur seluruh parameter penerbangan dan penilaian layanan secara'
            ' manual.'
        ),
        'class': 'Business',
        'travel': 'Business travel',
        'distance': 1200,
        'dep_delay': 0,
        'arr_delay': 0,
        'wifi': 4,
        'online_boarding': 4,
        'seat': 4,
        'ent': 4,
        'clean': 4,
    },
    'Boeing 777-300ER (Full Service Long-Haul)': {
        'desc': (
            'Armada internasional jarak jauh dengan fasilitas hiburan kabin &'
            ' layanan penuh.'
        ),
        'class': 'Business',
        'travel': 'Business travel',
        'distance': 3800,
        'dep_delay': 5,
        'arr_delay': 0,
        'wifi': 5,
        'online_boarding': 5,
        'seat': 5,
        'ent': 5,
        'clean': 5,
    },
    'Airbus A320 (Domestik Ekonomi Reguler)': {
        'desc': (
            'Armada jarak menengah rute domestik standar dengan kelas kabin'
            ' ekonomi.'
        ),
        'class': 'Eco',
        'travel': 'Personal Travel',
        'distance': 650,
        'dep_delay': 15,
        'arr_delay': 10,
        'wifi': 3,
        'online_boarding': 3,
        'seat': 3,
        'ent': 3,
        'clean': 4,
    },
    'ATR 72-600 (Regional / Low-Cost Delay)': {
        'desc': (
            'Simulasi penerbangan jarak pendek dengan fasilitas terbatas dan'
            ' risiko keterlambatan tinggi.'
        ),
        'class': 'Eco',
        'travel': 'Personal Travel',
        'distance': 280,
        'dep_delay': 95,
        'arr_delay': 105,
        'wifi': 1,
        'online_boarding': 2,
        'seat': 2,
        'ent': 1,
        'clean': 2,
    },
}

# ---------------------------------------------------------
# Sidebar Navigasi
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('### AEROSENSE INTELLIGENCE')
    st.caption('Aviation Satisfaction Analytics Engine')
    st.divider()

    page = st.radio(
        'MENU UTAMA',
        ['Simulasi & Analisis Pesawat', 'Performa & Evaluasi Model'],
    )
    st.divider()

    model_choice = st.selectbox(
        'PILIH ARSITEKTUR MODEL',
        [
            'XGBoost Classifier',
            'Feedforward Neural Network (MLP)',
            'Random Forest Classifier',
        ],
    )
    st.divider()

    st.markdown(
        "<small style='color:#64748B;'>Dataset: Airline Passenger"
        ' Satisfaction<br>Total Data Latih: 103.904 baris<br>Fitur Aktif: 22'
        ' variabel<br>Model: XGBoost, MLP & Random Forest<br>UAP Pembelajaran'
        ' Mesin — UMM</small>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------
st.markdown(
    """
<div class="hero-banner">
    <span class="hero-tag">Live Inference & Explainable Analytics</span>
    <p class="hero-title">AeroSense: Flight Satisfaction Prediction</p>
    <p class="hero-sub">Dashboard simulasi dan prediksi kepuasan penumpang berbasis armada pesawat dengan analisis otomatis proses kerja 3 model: <strong>XGBoost</strong>, <strong>Feedforward Neural Network (MLP)</strong>, dan <strong>Random Forest</strong>.</p>
</div>
""",
    unsafe_allow_html=True,
)

# =========================================================
# HALAMAN 1: SIMULASI & ANALISIS PESAWAT
# =========================================================
if page == 'Simulasi & Analisis Pesawat':

    # Pemilihan Armada Pesawat
    st.markdown(
        '<div class="sec-title">01. Pilih Profil Armada Pesawat (Preset'
        ' Skenario)</div>',
        unsafe_allow_html=True,
    )
    selected_aircraft = st.selectbox(
        'Pilih jenis pesawat untuk mengisi profil penerbangan secara otomatis:',
        list(AIRCRAFT_PRESETS.keys()),
    )
    preset = AIRCRAFT_PRESETS[selected_aircraft]

    st.markdown(
        f"""
    <div class="aircraft-card">
        <strong style="color:#38BDF8; font-size:0.95rem;">{selected_aircraft}</strong><br>
        <span style="color:#CBD5E1; font-size:0.86rem;">{preset['desc']}</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Form Input 3 Kolom
    col1, col2, col3 = st.columns(3, gap='medium')

    with col1:
        st.markdown(
            '<div class="sec-title">02. Data Demografi & Rute</div>',
            unsafe_allow_html=True,
        )
        gender = st.selectbox('Jenis Kelamin', encoders['Gender'].classes_)
        customer_type = st.selectbox(
            'Tipe Pelanggan', encoders['Customer Type'].classes_
        )
        age = st.number_input('Usia Penumpang', min_value=7, max_value=85, value=34)

        travel_idx = list(encoders['Type of Travel'].classes_).index(
            preset['travel']
        )
        travel_type = st.selectbox(
            'Tujuan Perjalanan',
            encoders['Type of Travel'].classes_,
            index=travel_idx,
        )

        class_idx = list(encoders['Class'].classes_).index(preset['class'])
        flight_class = st.selectbox(
            'Kelas Kabin', encoders['Class'].classes_, index=class_idx
        )

        flight_distance = st.number_input(
            'Jarak Penerbangan (mil)',
            min_value=30,
            max_value=5000,
            value=preset['distance'],
        )
        dep_delay = st.number_input(
            'Keterlambatan Berangkat (menit)',
            min_value=0,
            max_value=1500,
            value=preset['dep_delay'],
        )
        arr_delay = st.number_input(
            'Keterlambatan Tiba (menit)',
            min_value=0,
            max_value=1500,
            value=preset['arr_delay'],
        )

    with col2:
        st.markdown(
            '<div class="sec-title">03. Layanan Digital & Kabin (0-5)</div>',
            unsafe_allow_html=True,
        )
        wifi = st.slider('Inflight Wifi Service', 0, 5, preset['wifi'])
        dep_arr_time = st.slider('Departure / Arrival Time Convenient', 0, 5, 3)
        online_booking = st.slider('Ease of Online Booking', 0, 5, preset['wifi'])
        gate_loc = st.slider('Gate Location', 0, 5, 3)
        food = st.slider('Food and Drink', 0, 5, 3)
        online_boarding = st.slider(
            'Online Boarding', 0, 5, preset['online_boarding']
        )
        seat_comfort = st.slider('Seat Comfort', 0, 5, preset['seat'])

    with col3:
        st.markdown(
            '<div class="sec-title">04. Fasilitas & Operasional (0-5)</div>',
            unsafe_allow_html=True,
        )
        entertainment = st.slider('Inflight Entertainment', 0, 5, preset['ent'])
        onboard_service = st.slider('On-board Service', 0, 5, 4)
        leg_room = st.slider('Leg Room Service', 0, 5, preset['seat'])
        baggage = st.slider('Baggage Handling', 0, 5, 4)
        checkin = st.slider('Check-in Service', 0, 5, 4)
        inflight_service = st.slider('Inflight Service', 0, 5, 4)
        cleanliness = st.slider('Cleanliness', 0, 5, preset['clean'])

    st.write('')
    if st.button(
        'JALANKAN ANALISIS & PREDIKSI MODEL',
        type='primary',
        use_container_width=True,
    ):

        # Animasi Pipeline Pemrosesan Data -> Model -> Hasil
        with st.status('Memproses alur inferensi model...', expanded=True) as status:
            st.write(
                'Tahap 1/4: Mengkodekan fitur kategorikal (`Gender`, `Customer Type`,'
                ' `Travel`, `Class`)...'
            )
            time.sleep(0.45)

            input_dict = {
                'Gender': encoders['Gender'].transform([gender])[0],
                'Customer Type': (
                    encoders['Customer Type'].transform([customer_type])[0]
                ),
                'Age': age,
                'Type of Travel': (
                    encoders['Type of Travel'].transform([travel_type])[0]
                ),
                'Class': encoders['Class'].transform([flight_class])[0],
                'Flight Distance': flight_distance,
                'Inflight wifi service': wifi,
                'Departure/Arrival time convenient': dep_arr_time,
                'Ease of Online booking': online_booking,
                'Gate location': gate_loc,
                'Food and drink': food,
                'Online boarding': online_boarding,
                'Seat comfort': seat_comfort,
                'Inflight entertainment': entertainment,
                'On-board service': onboard_service,
                'Leg room service': leg_room,
                'Baggage handling': baggage,
                'Checkin service': checkin,
                'Inflight service': inflight_service,
                'Cleanliness': cleanliness,
                'Departure Delay in Minutes': dep_delay,
                'Arrival Delay in Minutes': arr_delay,
            }
            input_df = pd.DataFrame([input_dict])[feature_names]

            st.write(
                'Tahap 2/4: Mempersiapkan skala data dan meneruskan 22 fitur ke'
                ' arsitektur model...'
            )
            time.sleep(0.45)

            if model_choice == 'XGBoost Classifier':
                st.write(
                    'Tahap 3/4: Menjalankan evaluasi pohon keputusan berjenjang'
                    ' (*gradient boosted trees*) pada XGBoost...'
                )
                pred = xgb_model.predict(input_df)[0]
                proba = xgb_model.predict_proba(input_df)[0]
                model_explain = (
                    'Model **XGBoost Classifier** memproses data input Anda melalui'
                    ' **150 pohon keputusan** secara berurutan. Setiap pohon mengoreksi'
                    ' kesalahan pohon sebelumnya untuk menilai kombinasi fitur utama'
                    ' seperti **Online Boarding**, **Inflight Wifi Service**, dan'
                    ' **Class**.'
                )
            elif model_choice == 'Feedforward Neural Network (MLP)':
                st.write(
                    'Tahap 3/4: Menormalisasi fitur dengan StandardScaler dan'
                    ' mengalirkan ke hidden layer MLP (128 → 64 → 32)...'
                )
                input_scaled = scaler.transform(input_df)
                pred = fnn_model.predict(input_scaled)[0]
                proba = fnn_model.predict_proba(input_scaled)[0]
                model_explain = (
                    'Model **Feedforward Neural Network (MLP)** menormalisasi angka'
                    ' input Anda terlebih dahulu menggunakan `StandardScaler`, lalu'
                    ' meneruskannya ke 3 lapisan tersembunyi (**128 → 64 → 32 neuron**)'
                    ' dengan aktivasi ReLU hingga menghasilkan skor probabilitas akhir.'
                )
            else:
                st.write(
                    'Tahap 3/4: Menjalankan pemungutan suara (*majority voting*) dari'
                    ' 100 pohon keputusan acak pada Random Forest...'
                )
                pred = rf_model.predict(input_df)[0]
                proba = rf_model.predict_proba(input_df)[0]
                model_explain = (
                    'Model **Random Forest Classifier** memproses data input Anda'
                    ' secara paralel melalui **100 pohon keputusan independen**'
                    ' (*bagging*). Keputusan akhir ditentukan dari rata-rata'
                    ' probabilitas seluruh pohon untuk menghasilkan prediksi yang'
                    ' stabil dan tahan terhadap *overfitting*.'
                )

            time.sleep(0.45)
            st.write(
                'Tahap 4/4: Menyusun visualisasi hasil dan penjelasan faktor'
                ' penentu...'
            )
            time.sleep(0.3)
            status.update(
                label='Analisis selesai! Hasil dan grafik berhasil diperbarui.',
                state='complete',
                expanded=False,
            )

        # Tampilan Hasil Utama + Grafik Kontras
        st.divider()
        r_col1, r_col2 = st.columns([1.15, 1], gap='large')

        with r_col1:
            if pred == 1:
                st.markdown(
                    f"""
                <div class="res-win">
                    <div class="res-badge">Keputusan Model ({model_choice}) | {selected_aircraft}</div>
                    <div class="res-big">SATISFIED (PUAS)</div>
                    <p style="margin:0; font-size:0.95rem;">Tingkat Keyakinan Prediksi: <strong>{proba[1]*100:.2f}%</strong></p>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                <div class="res-loss">
                    <div class="res-badge">Keputusan Model ({model_choice}) | {selected_aircraft}</div>
                    <div class="res-big">NEUTRAL / DISSATISFIED</div>
                    <p style="margin:0; font-size:0.95rem;">Tingkat Keyakinan Prediksi: <strong>{proba[0]*100:.2f}%</strong></p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            # Penjelasan Otomatis Mengapa Hasilnya Seperti Itu
            alasan_poin = []
            if online_boarding >= 4:
                alasan_poin.append(
                    'Skor **Online Boarding tinggi** (salah satu faktor paling dominan'
                    ' dalam dataset).'
                )
            elif online_boarding <= 2:
                alasan_poin.append(
                    'Skor **Online Boarding rendah**, yang sangat menekan peluang'
                    ' kepuasan penumpang.'
                )

            if wifi >= 4:
                alasan_poin.append(
                    'Layanan **Inflight Wifi Service** dinilai memuaskan.'
                )
            elif wifi <= 2:
                alasan_poin.append(
                    'Kualitas **Inflight Wifi Service rendah** menurunkan persepsi'
                    ' kenyamanan kabin.'
                )

            if flight_class == 'Business':
                alasan_poin.append(
                    'Penumpang **Kelas Bisnis** secara historis memiliki tingkat'
                    ' kepuasan jauh lebih tinggi.'
                )
            else:
                alasan_poin.append(
                    f'Penumpang kelas **{flight_class}** lebih sensitif terhadap'
                    ' kualitas kursi dan keterlambatan.'
                )

            if arr_delay > 30:
                alasan_poin.append(
                    f'Terjadi **keterlambatan tiba signifikan ({arr_delay} menit)** yang'
                    ' memperbesar risiko ketidakpuasan.'
                )

            bullet_html = ''.join(
                [f"<li style='margin-bottom:4px;'>{p}</li>" for p in alasan_poin]
            )
            st.markdown(
                f"""
            <div class="explain-box">
                <div class="explain-title">Penjelasan Alur Model & Hasil Eksperimen</div>
                <p style="font-size:0.88rem; color:#E2E8F0; margin-bottom:0.6rem;">{model_explain}</p>
                <ul style="font-size:0.86rem; color:#CBD5E1; padding-left:1.2rem; margin:0;">
                    {bullet_html}
                </ul>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with r_col2:
            # Grafik 1: Probabilitas Kelas (Dark Theme)
            st.markdown(
                '<div class="sec-title">Distribusi Probabilitas Keputusan</div>',
                unsafe_allow_html=True,
            )
            fig, ax = plt.subplots(figsize=(5.5, 2.5))
            fig.patch.set_facecolor('#111827')
            ax.set_facecolor('#111827')
            classes = ['Neutral / Dissatisfied', 'Satisfied']
            values = [proba[0] * 100, proba[1] * 100]
            colors = ['#EF4444', '#10B981']
            bars = ax.barh(classes, values, color=colors, height=0.52)
            ax.set_xlim(0, 112)
            ax.tick_params(axis='both', colors='#E2E8F0', labelsize=9)
            ax.set_xlabel('Probabilitas (%)', color='#94A3B8', fontsize=9)
            for s in ['top', 'right']:
                ax.spines[s].set_visible(False)
            for s in ['left', 'bottom']:
                ax.spines[s].set_color('#334155')
            for bar, val in zip(bars, values):
                ax.text(
                    val + 1.8,
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:.1f}%',
                    va='center',
                    color='#FFFFFF',
                    fontweight='bold',
                    fontsize=9,
                )
            plt.tight_layout()
            st.pyplot(fig)

            # Grafik 2: Profil Skor Layanan Penumpang
            st.markdown(
                '<div class="sec-title" style="margin-top:0.8rem;">Profil Skor'
                ' Layanan Penumpang (0-5)</div>',
                unsafe_allow_html=True,
            )
            layanan_labels = [
                'Wifi',
                'Boarding',
                'Kursi',
                'Hiburan',
                'Kebersihan',
                'Check-in',
            ]
            layanan_scores = [
                wifi,
                online_boarding,
                seat_comfort,
                entertainment,
                cleanliness,
                checkin,
            ]

            fig2, ax2 = plt.subplots(figsize=(5.5, 2.6))
            fig2.patch.set_facecolor('#111827')
            ax2.set_facecolor('#111827')
            bar_colors = [
                '#10B981' if v >= 4 else ('#F59E0B' if v == 3 else '#EF4444')
                for v in layanan_scores
            ]
            ax2.bar(layanan_labels, layanan_scores, color=bar_colors, width=0.55)
            ax2.set_ylim(0, 5.5)
            ax2.axhline(3, color='#64748B', linestyle='--', linewidth=1, alpha=0.7)
            ax2.tick_params(axis='both', colors='#E2E8F0', labelsize=8.5)
            for s in ['top', 'right']:
                ax2.spines[s].set_visible(False)
            for s in ['left', 'bottom']:
                ax2.spines[s].set_color('#334155')
            plt.tight_layout()
            st.pyplot(fig2)

# =========================================================
# HALAMAN 2: PERFORMA & EVALUASI MODEL
# =========================================================
else:
    st.markdown(
        '<div class="sec-title">Ringkasan Komparasi Performa Ketiga Model</div>',
        unsafe_allow_html=True,
    )
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            '<div class="kpi-card" style="border-top-color:#38BDF8;"><div'
            ' class="kpi-label">XGBoost Classifier</div><div'
            ' class="kpi-num">96.43% <span style="font-size:0.85rem;'
            ' color:#94A3B8;">Acc</span></div><div style="font-size:0.82rem;'
            ' color:#CBD5E1; margin-top:4px;">F1-Score: 95.82%</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            '<div class="kpi-card" style="border-top-color:#10B981;"><div'
            ' class="kpi-label">FNN (MLP)</div><div class="kpi-num">96.03% <span'
            ' style="font-size:0.85rem; color:#94A3B8;">Acc</span></div><div'
            ' style="font-size:0.82rem; color:#CBD5E1; margin-top:4px;">F1-Score:'
            ' 95.36%</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            '<div class="kpi-card" style="border-top-color:#F59E0B;"><div'
            ' class="kpi-label">Random Forest Classifier</div><div'
            ' class="kpi-num">96.25% <span style="font-size:0.85rem;'
            ' color:#94A3B8;">Acc</span></div><div style="font-size:0.82rem;'
            ' color:#CBD5E1; margin-top:4px;">F1-Score: 95.62%</div></div>',
            unsafe_allow_html=True,
        )

    st.write('')
    st.markdown(
        '<div class="explain-box" style="border-left-color:#38BDF8;"><div'
        ' class="explain-title" style="color:#38BDF8;">Analisis Perbandingan'
        ' Eksperimen (3 Model)</div><p style="font-size:0.9rem; color:#CBD5E1;'
        ' margin:0;">Berdasarkan hasil pengujian terhadap 20.781 data uji (20%'
        ' dari 103.904 baris), model berbasis pohon (<strong>XGBoost</strong> &'
        ' <strong>Random Forest</strong>) sangat kompetitif dan sedikit unggul'
        ' dibandingkan <strong>Feedforward Neural Network (MLP)</strong>. Hal'
        ' ini wajar pada data tabular campuran (<em>numerical</em> &'
        ' <em>categorical</em>) karena algoritma berbasis pohon keputusan lebih'
        ' efisien menangkap interaksi aturan diskrit seperti skala rating 0–5 dan'
        ' kelas kabin.</p></div>',
        unsafe_allow_html=True,
    )

    st.write('')
    c_left, c_right = st.columns(2, gap='medium')
    with c_left:
        st.markdown(
            '<div class="sec-title">Confusion Matrix</div>', unsafe_allow_html=True
        )
        st.image('evaluasi_model.png', use_container_width=True)

    with c_right:
        st.markdown(
            '<div class="sec-title">10 Fitur Paling Berpengaruh (XGBoost)</div>',
            unsafe_allow_html=True,
        )
        importances = xgb_model.feature_importances_
        fi_df = pd.DataFrame({'Fitur': feature_names, 'Skor': importances})
        fi_df = fi_df.sort_values(by='Skor', ascending=True).tail(10)

        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        ax.barh(fi_df['Fitur'], fi_df['Skor'], color='#38BDF8', height=0.65)
        ax.set_xlabel('Importance Score', fontsize=9, color='#94A3B8')
        ax.tick_params(axis='both', labelsize=8.5, colors='#E2E8F0')
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        for s in ['left', 'bottom']:
            ax.spines[s].set_color('#334155')
        plt.tight_layout()
        st.pyplot(fig)