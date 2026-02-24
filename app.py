import streamlit as st
import pandas as pd
import joblib
from src.predict import predict

import os

if not os.path.exists("model/crop_model.pkl"):
    from src.train_model import train
    train()

st.set_page_config(page_title="Crop Yield Predictor", layout="centered")

# Load model metrics
metrics = joblib.load("model/metrics.pkl")

# Page Title
st.title("🌾 Crop Yield Prediction App")
st.markdown("### Welcome!")
st.write(
    "Use this application to estimate crop yield based on agricultural and environmental factors."
)

st.markdown("---")

# Sidebar – Model Information
st.sidebar.header("📊 Model Performance")
st.sidebar.write("This prediction is powered by a Machine Learning model.")
st.sidebar.write(f"**R² Score:** {metrics['r2']:.3f}")
st.sidebar.write(f"**MAE:** {metrics['mae']:.3f}")
st.sidebar.write("Higher R² indicates better model accuracy.")

# Load dataset for dropdown options
df = pd.read_csv("data/crop_yield.csv")

states = sorted(df["State"].unique())
crops = sorted(df["Crop"].unique())
seasons = sorted(df["Season"].unique())

st.markdown("## Step 1: Select Crop Information")

state = st.selectbox(
    "📍 Select State",
    states,
    help="Choose the state where the crop is cultivated."
)

crop = st.selectbox(
    "🌾 Select Crop",
    crops,
    help="Choose the crop you want to predict yield for."
)

season = st.selectbox(
    "☀️ Select Season",
    seasons,
    help="Select the growing season (e.g., Kharif, Rabi)."
)

st.markdown("---")
st.markdown("## Step 2: Enter Agricultural Details")

area = st.number_input(
    "📏 Area (in hectares)",
    min_value=0.0,
    value=None,
    placeholder="Example: 2.5",
    help="Enter the total cultivated land area in hectares."
)

rainfall = st.number_input(
    "🌧 Annual Rainfall (in mm)",
    min_value=0.0,
    value=None,
    placeholder="Example: 1200",
    help="Enter the total annual rainfall in millimeters."
)

fertilizer = st.number_input(
    "🧪 Fertilizer Usage",
    min_value=0.0,
    value=None,
    placeholder="Example: 50",
    help="Enter the amount of fertilizer used."
)

pesticide = st.number_input(
    "🐛 Pesticide Usage",
    min_value=0.0,
    value=None,
    placeholder="Example: 30",
    help="Enter the amount of pesticide used."
)

st.markdown("---")

if st.button("🚀 Predict Yield"):

    if None in [area, rainfall, fertilizer, pesticide]:
        st.warning("⚠ Please fill in all required fields before predicting.")
    else:
        input_data = {
            "State": state,
            "Crop": crop,
            "Season": season,
            "Area": area,
            "Annual_Rainfall": rainfall,
            "Fertilizer": fertilizer,
            "Pesticide": pesticide
        }

        result = predict(input_data)

        st.success(f"🌾 Estimated Crop Yield: {result:.2f}")

        st.info(
            "Note: This prediction is generated using a Machine Learning model "
            "and may vary depending on real-world conditions."
        )