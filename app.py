import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Music Popularity Predictor", page_icon="🎵", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); color: white; }
h1 {
    text-align: center; font-size: 2.8rem !important; font-weight: 900 !important;
    background: linear-gradient(90deg, #f953c6, #b91d73);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
h3 { text-align: center; color: #cccccc !important; font-weight: 400 !important; }
h2 { color: #f953c6 !important; border-bottom: 2px solid #f953c6; padding-bottom: 6px; margin-top: 24px !important; }
label { color: #e0e0e0 !important; font-weight: 500 !important; }
.stNumberInput input { background-color: #1e1b3a !important; color: white !important; border: 1px solid #f953c6 !important; border-radius: 8px !important; }
.stSelectbox > div > div { background-color: #1e1b3a !important; color: white !important; border: 1px solid #f953c6 !important; border-radius: 8px !important; }
.stButton > button {
    background: linear-gradient(90deg, #f953c6, #b91d73) !important;
    color: white !important; font-size: 1.2rem !important; font-weight: 700 !important;
    border: none !important; border-radius: 50px !important; padding: 14px 60px !important;
    width: 100% !important; margin-top: 20px !important;
    box-shadow: 0 4px 20px rgba(249,83,198,0.4) !important;
}
.card { background: rgba(255,255,255,0.05); border: 1px solid rgba(249,83,198,0.3); border-radius: 16px; padding: 20px 28px; margin-bottom: 20px; }
.hit-box { background: linear-gradient(135deg, #f953c6, #b91d73); border-radius: 20px; padding: 30px; text-align: center; font-size: 2rem; font-weight: 900; color: white; box-shadow: 0 8px 32px rgba(249,83,198,0.5); }
.nohit-box { background: linear-gradient(135deg, #434343, #000000); border-radius: 20px; padding: 30px; text-align: center; font-size: 2rem; font-weight: 900; color: white; }
.prob-bar { background: rgba(255,255,255,0.1); border-radius: 50px; height: 20px; margin-top: 12px; overflow: hidden; }
.prob-fill { height: 20px; border-radius: 50px; background: linear-gradient(90deg, #f953c6, #b91d73); }
.metric-box { background: rgba(249,83,198,0.1); border: 1px solid rgba(249,83,198,0.4); border-radius: 12px; padding: 14px; text-align: center; }
.metric-label { font-size: 0.85rem; color: #cccccc; }
.metric-value { font-size: 1.4rem; font-weight: 700; color: #f953c6; }
hr { border: none; border-top: 1px solid rgba(249,83,198,0.3); margin: 28px 0; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model  = joblib.load('music_model_v4.pkl')
    scaler = joblib.load('scaler_v4.pkl')
    return model, scaler

model, scaler = load_model()

st.markdown("<h1>🎵 Music Popularity Predictor</h1>", unsafe_allow_html=True)
st.markdown("<h3>Predicting Music Hits using Support Vector Machine & Trend Analysis</h3>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("## 🎼 Audio Features")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    danceability     = st.slider("Danceability", 0.0, 1.0, 0.65, help="How suitable the track is for dancing (0–1)")
    energy           = st.slider("Energy", 0.0, 1.0, 0.62, help="Intensity and activity level (0–1)")
    loudness         = st.slider("Loudness (dB)", -30.0, 0.0, -7.5, help="Overall loudness in decibels")
    speechiness      = st.slider("Speechiness", 0.0, 1.0, 0.08, help="Presence of spoken words (0–1)")
    acousticness     = st.slider("Acousticness", 0.0, 1.0, 0.20, help="How acoustic the track is (0–1)")
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.01, help="Likelihood of no vocals (0–1)")
    valence          = st.slider("Valence (Positivity)", 0.0, 1.0, 0.55, help="Musical positiveness (0–1)")
    tempo            = st.number_input("Tempo (BPM)", 60.0, 200.0, 122.0, help="Speed in beats per minute")
    liveness         = st.slider("Liveness", 0.0, 1.0, 0.15, help="Presence of live audience in recording (0–1)")
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown("## 📊 Streaming & Engagement Metrics")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    streams              = st.number_input("Total Streams", 0, 5000000000, 500000000, help="Total number of streams")
    in_spotify_playlists = st.number_input("Spotify Playlist Appearances", 0, 60000, 3000)
    in_apple_playlists   = st.number_input("Apple Music Playlist Appearances", 0, 700, 50)
    in_deezer_playlists  = st.number_input("Deezer Playlist Appearances", 0, 15000, 300)
    in_shazam_charts     = st.number_input("Shazam Chart Appearances", 0, 200000, 1000)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict = st.button("🎯 ANALYZE SONG")

    if predict:
        input_data = np.array([[
            danceability, energy, loudness, speechiness,
            acousticness, instrumentalness, valence, tempo, liveness,
            streams, in_spotify_playlists, in_apple_playlists,
            in_deezer_playlists, in_shazam_charts
        ]])
        scaled     = scaler.transform(input_data)
        prediction = model.predict(scaled)
        probability = model.predict_proba(scaled)[0][1]
        prob_pct    = int(probability * 100)

        st.markdown("<br>", unsafe_allow_html=True)
        if prediction[0] == 1:
            st.balloons()
            st.markdown('<div class="hit-box">🔥 THIS IS A HIT!</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="nohit-box">🎵 NOT A HIT</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="metric-box"><div class="metric-label">Popularity Probability</div><div class="metric-value">{prob_pct}%</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-box"><div class="metric-label">Total Streams</div><div class="metric-value">{streams:,}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-box"><div class="metric-label">Model</div><div class="metric-value">SVM (RBF)</div></div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="prob-bar">
            <div class="prob-fill" style="width:{prob_pct}%"></div>
        </div>
        <p style="text-align:center;color:#cccccc;margin-top:6px;">Popularity Score: {prob_pct}%</p>
        """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<p style='text-align:center;color:#888;font-size:0.85rem;'>
Music Popularity Prediction Using SVM & Trend Analysis &nbsp;|&nbsp;
Abdulhamid Abdulhadi Shaba (FT22ACMP0251) &nbsp;|&nbsp;
Supervisor: Dr. A.S. Abdullah &nbsp;|&nbsp;
Nasarawa State University, Keffi
</p>
""", unsafe_allow_html=True)
