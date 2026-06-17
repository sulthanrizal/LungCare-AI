import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Kanker Paru-Paru",
    layout="centered"
)

st.title("Aplikasi Prediksi Risiko Kanker Paru-Paru")
st.write("Isi formulir gejala di bawah ini untuk melihat hasil analisis risiko kesehatan Anda.")

MODEL_PATH = "model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("File model model.pkl tidak ditemukan. Silakan jalankan train.py terlebih dahulu.")
else:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with st.form("prediction_form"):
        st.subheader("Data Pasien dan Gejala")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
            age = st.slider("Umur", min_value=1, max_value=100, value=50)
            smoking = st.selectbox("Apakah Merokok?", ["Tidak", "Ya"])
            yellow_fingers = st.selectbox("Jari Menguning (Yellow Fingers)?", ["Tidak", "Ya"])
            anxiety = st.selectbox("Sering Mengalami Kecemasan (Anxiety)?", ["Tidak", "Ya"])
            peer_pressure = st.selectbox("Tekanan Teman Sebaya (Peer Pressure)?", ["Tidak", "Ya"])
            chronic_disease = st.selectbox("Memiliki Penyakit Kronis?", ["Tidak", "Ya"])
            fatigue = st.selectbox("Mudah Lelah (Fatigue)?", ["Tidak", "Ya"])

        with col2:
            allergy = st.selectbox("Memiliki Alergi?", ["Tidak", "Ya"])
            wheezing = st.selectbox("Napas Berbunyi (Wheezing)?", ["Tidak", "Ya"])
            alcohol = st.selectbox("Mengonsumsi Alkohol?", ["Tidak", "Ya"])
            coughing = st.selectbox("Sering Batuk?", ["Tidak", "Ya"])
            shortness_of_breath = st.selectbox("Sering Sesak Napas?", ["Tidak", "Ya"])
            swallowing_diff = st.selectbox("Kesulitan Menelan?", ["Tidak", "Ya"])
            chest_pain = st.selectbox("Nyeri Dada?", ["Tidak", "Ya"])

        submitted = st.form_submit_button("Prediksi Hasil")

    if submitted:
        gender_val = 1 if gender == "Laki-laki" else 0
        smoking_val = 1 if smoking == "Ya" else 0
        yellow_fingers_val = 1 if yellow_fingers == "Ya" else 0
        anxiety_val = 1 if anxiety == "Ya" else 0
        peer_pressure_val = 1 if peer_pressure == "Ya" else 0
        chronic_val = 1 if chronic_disease == "Ya" else 0
        fatigue_val = 1 if fatigue == "Ya" else 0
        allergy_val = 1 if allergy == "Ya" else 0
        wheezing_val = 1 if wheezing == "Ya" else 0
        alcohol_val = 1 if alcohol == "Ya" else 0
        coughing_val = 1 if coughing == "Ya" else 0
        shortness_val = 1 if shortness_of_breath == "Ya" else 0
        swallowing_val = 1 if swallowing_diff == "Ya" else 0
        chest_val = 1 if chest_pain == "Ya" else 0

        features = np.array([[
            gender_val, age, smoking_val, yellow_fingers_val, anxiety_val,
            peer_pressure_val, chronic_val, fatigue_val, allergy_val,
            wheezing_val, alcohol_val, coughing_val, shortness_val,
            swallowing_val, chest_val
        ]])

        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities[prediction] * 100

        st.subheader("Hasil Analisis:")
        
        if prediction == 1:
            st.error("Hasil: Risiko Tinggi Terkena Kanker Paru-Paru")
            st.info(f"Tingkat Keyakinan Model (Confidence Score): {confidence:.2f}%")
        else:
            st.success("Hasil: Risiko Rendah Terkena Kanker Paru-Paru")
            st.info(f"Tingkat Keyakinan Model (Confidence Score): {confidence:.2f}%")
