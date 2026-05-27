import streamlit as st
import joblib
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Memuat model
model_path = os.path.join(
    os.path.dirname(__file__),
    'model',
    'diabetes_model.pkl'
)

try:
    model = joblib.load(model_path)
except FileNotFoundError:
    st.error(f"File model tidak ditemukan di {model_path}")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Judul aplikasi
st.title("Aplikasi Prediksi Diabetes")
st.write("Silakan masukkan data berikut untuk memprediksi risiko diabetes.")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies (Jumlah Kehamilan)",
        min_value=0,
        step=1
    )

    glucose = st.number_input(
        "Glucose (Kadar Gula)",
        min_value=0.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure (Tekanan Darah)",
        min_value=0.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness (Ketebalan Kulit)",
        min_value=0.0
    )

with col2:
    insulin = st.number_input(
        "Insulin",
        min_value=0.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0
    )

    dpf = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0
    )

    age = st.number_input(
        "Age",
        min_value=0,
        step=1
    )

if st.button("Prediksi"):

    input_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("Anda Terkena Diabetes")
    else:
        st.success("Anda Tidak Terkena Diabetes")