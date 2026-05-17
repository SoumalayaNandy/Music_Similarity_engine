import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub

print("Loading YAMNet model...")
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")
print("YAMNet loaded successfully")


def extract_advanced_embedding(file_path):

    # -------- Load audio --------
    y, sr = librosa.load(file_path, sr=22050, mono=True)

    # -------- Deep embedding (Model 7) --------
    waveform = librosa.resample(y, orig_sr=sr, target_sr=16000)
    waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)

    scores, embeddings, spectrogram = yamnet_model(waveform)
    emb7 = np.mean(embeddings.numpy(), axis=0)

    # -------- Harmonic chroma (Model 8) --------
    y_harmonic = librosa.effects.harmonic(y)
    chroma = librosa.feature.chroma_stft(y=y_harmonic, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    norm = np.linalg.norm(chroma_mean)
    if norm > 0:
        chroma_mean = chroma_mean / norm

    # -------- Tonnetz features --------
    tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)
    tonnetz_mean = np.mean(tonnetz, axis=1)

    # -------- Rhythm features --------
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)

    rhythm_features = np.array([
        tempo,
        np.mean(onset_env),
        np.std(onset_env)
    ])

    # -------- Combine all features --------
    hybrid = np.hstack((
        emb7,
        chroma_mean,
        tonnetz_mean,
        rhythm_features
    ))

    return hybrid.astype("float32")