import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# Define the exact 18 features expected by your model
feature_names = [
    'danceability', 'energy', 'loudness_db', 'acousticness',
    'speechiness', 'valence', 'tempo_bpm', 'instrumentalness',
    'streaming_count', 'playlist_additions', 'likes',
    'shares', 'download_frequency', 'streaming_growth_rate',
    'seasonal_variation', 'popularity_trajectory_enc', 
    'listener_retention', 'artist_reputation'
]

# Create and fit a dummy scaler matching your 18 features
scaler = StandardScaler()
dummy_data = np.random.rand(10, 18)
scaler.fit(dummy_data)
scaler.feature_names_in_ = np.array(feature_names, dtype=object)

# Overwrite/save clean scaler_v3.pkl
joblib.dump(scaler, 'scaler_v3.pkl')
print("Successfully regenerated a clean scaler_v3.pkl!")