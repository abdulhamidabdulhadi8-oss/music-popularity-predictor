import streamlit as st
import joblib
import numpy as np

# 1. Load the trained model and scaler
model = joblib.load('music_model_v2.pkl')
scaler = joblib.load('scaler_v2.pkl')

# 2. Page setup
st.set_page_config(page_title="Music Hit Predictor", page_icon="🎵")
st.title("🎵 Music Popularity Predictor")
st.markdown("### Predicting 'Hits' using SVM & Trend Analysis")

# 3. Input sliders (matched to the new feature set)
col1, col2 = st.columns(2)

with col1:
    spotify_playlists = st.slider("Spotify Playlist Appearances", 0, 53000, 2200)
    apple_playlists = st.slider("Apple Music Playlist Appearances", 0, 700, 35)
    deezer_playlists = st.slider("Deezer Playlist Appearances", 0, 15000, 300)

with col2:
    danceability = st.slider("Danceability (%)", 0, 100, 60)
    acousticness = st.slider("Acousticness (%)", 0, 100, 20)
    energy = st.slider("Energy (%)", 0, 100, 65)

# 4. Run the prediction
if st.button("Analyze Song"):
    # Feature order must match training: in_spotify_playlists, in_apple_playlists,
    # in_deezer_playlists, danceability_%, acousticness_%, energy_%
    input_data = np.array([[spotify_playlists, apple_playlists, deezer_playlists,
                             danceability, acousticness, energy]])
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)

    st.divider()
    if prediction[0] == 1:
        st.balloons()
        st.success("### Prediction: THIS IS A HIT! 🔥")
    else:
        st.warning("### Prediction: NOT A HIT 🎵")
