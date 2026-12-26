
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("artifacts/best_model.pkl")

# Page settings
st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Crop Yield Prediction System")
st.write("Predict agricultural crop yield using Machine Learning")

st.divider()

# Input section
st.header("Enter Agricultural Details")

col1, col2 = st.columns(2)

with col1:
    region = st.selectbox(
        "Select Region",
        ["north", "south", "east", "west", "central"]
    )

    crop_type = st.selectbox(
        "Select Crop",
        ["wheat", "rice", "maize", "cotton", "millet"]
    )

    rainfall = st.number_input(
        "Rainfall (mm)", 250.5, 1499.8, 800.0
    )

    temperature = st.number_input(
        "Temperature (°C)", value=25.0
    )

with col2:
    nitrogen = st.number_input(
        "Soil Nitrogen", value=50.0
    )

    phosphorus = st.number_input(
        "Soil Phosphorus", value=30.0
    )

    potassium = st.number_input(
        "Soil Potassium", value=40.0
    )

    irrigation = st.number_input(
        "Irrigation Hours per Week", value=5.0
    )

# Prediction button
if st.button("Predict Crop Yield"):

    input_data = pd.DataFrame([{
        "region": region,
        "crop_type": crop_type,
        "rainfall_mm": rainfall,
        "temperature_c": temperature,
        "soil_nitrogen": nitrogen,
        "soil_phosphorus": phosphorus,
        "soil_potassium": potassium,
        "irrigation_hours_week": irrigation
    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Crop Yield: {prediction:.2f} tonnes/hectare"
    )

# Model results
st.divider()
st.header("Machine Learning Model Comparison")

results = pd.read_csv("artifacts/model_results.csv")

st.dataframe(results, use_container_width=True)

st.bar_chart(
    results.set_index("Model")["R2 Score"]
)

st.info(
    "This project uses a synthetic dataset. "
    "Predictions are for educational demonstration only."
)
