import streamlit as st
import pandas as pd
import joblib

# Load trained model and feature columns
model = joblib.load("model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# Page configuration
st.set_page_config(
    page_title="Autism ASD Detection",
    page_icon="🧠",
    layout="centered"
)

# Title
st.title("🧠 Autism Spectrum Disorder Detection System")

st.write(
    "Fill the screening details below to predict the likelihood of Autism Spectrum Disorder (ASD)."
)

st.markdown("---")

# -----------------------------
# Autism Screening Questions
# -----------------------------

questions = {
    "A1_Score": "Difficulty in social interaction",
    "A2_Score": "Poor eye contact",
    "A3_Score": "Repetitive behaviors",
    "A4_Score": "Difficulty understanding emotions",
    "A5_Score": "Communication difficulties",
    "A6_Score": "Sensitivity to sounds or lights",
    "A7_Score": "Difficulty making friends",
    "A8_Score": "Obsessive interests",
    "A9_Score": "Delayed response behavior",
    "A10_Score": "Difficulty adapting socially"
}

inputs = {}

# Create question dropdowns
for feature, question in questions.items():

    answer = st.selectbox(
        question,
        ["No", "Yes"]
    )

    # Convert Yes/No to 1/0
    inputs[feature] = 1 if answer == "Yes" else 0

st.markdown("---")

# -----------------------------
# Additional Features
# -----------------------------

age = st.slider(
    "Age",
    min_value=1,
    max_value=100,
    value=18
)

gender = st.selectbox(
    "Gender",
    ["m", "f"]
)

jaundice = st.selectbox(
    "Jaundice at Birth",
    ["yes", "no"]
)

autism_family = st.selectbox(
    "Family Member with Autism",
    ["yes", "no"]
)

st.markdown("---")

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict ASD"):

    # Create dataframe with all columns initialized to 0
    input_data = pd.DataFrame(
        [[0] * len(feature_columns)],
        columns=feature_columns
    )

    # Fill A1-A10 values
    for feature, value in inputs.items():
        if feature in input_data.columns:
            input_data.at[0, feature] = value

    # Fill age
    if "age" in input_data.columns:
        input_data.at[0, "age"] = age

    # Gender encoding
    gender_col = f"gender_{gender}"

    if gender_col in input_data.columns:
        input_data.at[0, gender_col] = 1

    # Jaundice encoding
    jaundice_col = f"jundice_{jaundice}"

    if jaundice_col in input_data.columns:
        input_data.at[0, jaundice_col] = 1

    # Autism family history encoding
    autism_col = f"austim_{autism_family}"

    if autism_col in input_data.columns:
        input_data.at[0, autism_col] = 1

    # Predict
    prediction = model.predict(input_data)[0]

    # Confidence score
    confidence = 0

    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(input_data)[0][1] * 100

    st.markdown("---")

    st.subheader("Prediction Result")

    # Display result
    if prediction == 1:
        st.error("⚠️ ASD Likely Detected (YES)")
    else:
        st.success("✅ ASD Not Detected (NO)")

    st.write(f"Prediction Confidence: {confidence:.2f}%")