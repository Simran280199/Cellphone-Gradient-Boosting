import streamlit as st
import numpy as np
from pathlib import Path

# Try to import joblib and provide a friendly error if it's missing
try:
    import joblib
except Exception:
    st.title("📱 Cellphone Price Prediction")
    st.error("Missing dependency: 'joblib'. Ensure 'joblib' is listed in requirements.txt and redeploy.")
    raise

# Locate model relative to this file
MODEL_PATH = Path(__file__).with_name("model.joblib")
if not MODEL_PATH.exists():
    st.title("📱 Cellphone Price Prediction")
    st.error(f"Model file not found: {MODEL_PATH.name}. Upload model.joblib to the app root and redeploy.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.title("📱 Cellphone Price Prediction")
st.write("Using Gradient Boosting Regressor")

st.header("Enter Phone Specifications")

# User Inputs
sale = st.number_input("Sale")
weight = st.number_input("Weight")
resolution = st.number_input("Resolution")
ppi = st.number_input("PPI")
cpu_core = st.number_input("CPU Cores")
cpu_freq = st.number_input("CPU Frequency")
internal_mem = st.number_input("Internal Memory")
ram = st.number_input("RAM")
rear_cam = st.number_input("Rear Camera")
front_cam = st.number_input("Front Camera")
battery = st.number_input("Battery")
thickness = st.number_input("Thickness")

if st.button("Predict Price"):
    input_data = np.array([[sale, weight, resolution, ppi,
                            cpu_core, cpu_freq, internal_mem,
                            ram, rear_cam, front_cam,
                            battery, thickness]])

    try:
        prediction = model.predict(input_data)
        st.success(f"💰 Predicted Phone Price: {round(prediction[0],2)}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")