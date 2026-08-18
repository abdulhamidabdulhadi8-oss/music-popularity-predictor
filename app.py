import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load the saved model and scaler (The Brain)
model = joblib.load('music_model_v3.pkl')
scaler = joblib.load('scaler_v4.pkl')

# 2. Setup the Web Interface (The Face)
st.set_page_config(page_title="Music Hit Predictor", page_icon="🎵")
st.title("🎵 Music Popularity Predictor")
st.markdown("### Predicting 'Hits' using SVM & Trend Analysis")

st.write("Adjust the sliders below based on a song's features to predict its popularity.")

# 3. User Inputs
col1, col2 = st.columns(2)

with col1:
    dance = st.slider("Danceability (0.0 - 1.0)", 0.0, 1.0, 0.6)
    energy = st.slider("Energy (0.0 - 1.0)", 0.0, 1.0, 0.7)
    acoustic = st.slider("Acousticness (0.0 - 1.0)", 0.0, 1.0, 0.2)

with col2:
    duration = st.number_input("Duration (in milliseconds)", value=210000)
    trend = st.slider("Artist Trend Score (Heat Index)", 0, 100, 75)

# 4. The Prediction Logic
if st.button("Analyze Song"):
    # Must be in the same order as your 'features' list in the model
    # ['acousticness', 'danceability', 'duration_ms', 'energy', 'artist_heat']
    input_data = np.array([[acoustic, dance, duration, energy, trend]])
    
    # Scale the input just like we did in training
    scaled_data = scaler.transform(input_data)
    
    # Make the prediction
    prediction = model.predict(scaled_data)
    
    st.divider()
    if prediction[0] == 1:
        st.balloons()
        st.success("### Prediction: THIS IS A HIT! 🔥")
        st.write("The SVM model suggests high popularity potential based on current trends.")
    else:
        st.error("### Prediction: NOT A HIT 📉")
        st.write("The model suggests this song might not reach mainstream popularity.")
