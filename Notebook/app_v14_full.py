import streamlit as st
from audiorecorder import audiorecorder
import librosa
import librosa.display 
import matplotlib.pyplot as plt 
import numpy as np
import faiss
import json
import tempfile
import os

from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av
import soundfile as sf

from feature_extractor71 import extract_embedding
from feature_extractor8 import extract_harmonic_embedding
from feature_extractor11 import extract_music_theory_embedding
from feature_extractor13 import extract_progression_embedding
import tensorflow as tf
import tensorflow_hub as hub
import pandas as pd

# Load model (do this once, preferably outside the function)
yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

# Automatically get class names from the model itself
class_map_path = yamnet_model.class_map_path().numpy().decode('utf-8')
yamnet_classes = list(pd.read_csv(class_map_path)['display_name'])

DATASET_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_small\fma_small"

# FIX: ADD YOUR EXACT METADATA PATH HERE
METADATA_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_metadata\fma_metadata\tracks.csv"

st.title("MusicAI Platform")

# -----------------------------
# Load Database & Metadata (FIXED)
# -----------------------------
@st.cache_resource
def load_database():
    index = faiss.read_index("faiss_index14.index")
    features = np.load("features14.npy")
    with open("filenames14.json") as f:
        filenames = json.load(f)
    return index, features, filenames

@st.cache_data
def load_metadata():
    if not os.path.exists(METADATA_PATH):
        st.warning("⚠️ Metadata tracks.csv not found! Displaying raw filenames instead.")
        return {}
    
    try:
        # FMA CSV uses a multi-level index (headers on row 0 and 1)
        tracks = pd.read_csv(METADATA_PATH, index_col=0, header=[0, 1])
        
        titles = tracks[('track', 'title')]
        artists = tracks[('artist', 'name')]
        
        metadata_dict = {}
        for track_id in tracks.index:
            title = str(titles.loc[track_id])
            artist = str(artists.loc[track_id])
            
            if title == "nan": title = "Unknown Title"
            if artist == "nan": artist = "Unknown Artist"
            
            # Match the zero-padded FMA filename format (e.g., ID 2 -> "000002.mp3")
            filename = f"{str(track_id).zfill(6)}.mp3"
            metadata_dict[filename] = f"{artist} - {title}"
            
        return metadata_dict
    except Exception as e:
        st.error(f"Failed to parse metadata: {e}")
        return {}

index, features, filenames = load_database()
track_metadata = load_metadata()

# -----------------------------
# Genre function 
# -----------------------------
def detect_genre(audio_path):
    waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
    waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)
    scores, embeddings, spectrogram = yamnet_model(waveform)
    
    mean_scores = np.mean(scores.numpy(), axis=0)
    top_indices = np.argsort(mean_scores)[::-1] 
    
    ignored_classes = ["Music", "Silence"]
    
    top_class = "Unknown"
    for idx in top_indices:
        detected_class = yamnet_classes[idx]
        if detected_class not in ignored_classes:
            top_class = detected_class
            break
            
    return top_class

# -----------------------------
# Embedding generator
# -----------------------------
def get_v14_embedding(path):
    emb7 = extract_embedding(path)
    emb8 = extract_harmonic_embedding(path)
    emb9 = np.hstack((emb7, emb8))
    emb11 = extract_music_theory_embedding(path)
    emb13 = extract_progression_embedding(path)
    emb14 = np.hstack((emb9, emb11, emb13)).astype("float32")
    return emb14

# -----------------------------
# Similarity explanation 
# -----------------------------
def explain_similarity(query, result):
    v9_q = query[:1036]
    v11_q = query[1036:1080]
    v13_q = query[1080:]

    v9_r = result[:1036]
    v11_r = result[1036:1080]
    v13_r = result[1080:]

    timbre = 1 / (1 + np.linalg.norm(v9_q - v9_r))
    theory = 1 / (1 + np.linalg.norm(v11_q - v11_r))
    progression = 1 / (1 + np.linalg.norm(v13_q - v13_r))

    return timbre, theory, progression

# -----------------------------
# Convert FMA filename to path
# -----------------------------
def get_song_path(song):
    folder = song[:3]
    return os.path.join(DATASET_PATH, folder, song)


# -----------------------------
# Visualization Generator
# -----------------------------
def generate_visualizations(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    hop_length = 512

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    mel_spect = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr, chroma=chroma)
    chroma_sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median)

    final_vector = get_v14_embedding(file_path)

    fig, ax = plt.subplots(nrows=6, ncols=1, figsize=(14, 25))
    fig.suptitle('Internal Feature Extraction & Embeddings', fontsize=22, fontweight='bold', y=0.97)

    img1 = librosa.display.specshow(librosa.power_to_db(mel_spect, ref=np.max), x_axis='time', y_axis='mel', sr=sr, ax=ax[0], cmap='magma')
    ax[0].set_title('Model 7: Deep Timbre Foundation (Mel-Spectrogram)', fontsize=14)
    fig.colorbar(img1, ax=ax[0], format='%+2.0f dB', pad=0.02)

    img2 = librosa.display.specshow(chroma, x_axis='time', y_axis='chroma', ax=ax[1], cmap='coolwarm')
    ax[1].set_title('Model 8: Harmony (Chromagram)', fontsize=14)
    fig.colorbar(img2, ax=ax[1], pad=0.02)

    img3 = librosa.display.specshow(tempogram, x_axis='time', y_axis='tempo', sr=sr, hop_length=hop_length, ax=ax[2], cmap='viridis')
    ax[2].set_title('Model 10: Advanced Rhythm (Tempogram)', fontsize=14)
    fig.colorbar(img3, ax=ax[2], pad=0.02)

    img4 = librosa.display.specshow(tonnetz, y_axis='tonnetz', x_axis='time', ax=ax[3], cmap='RdBu_r')
    ax[3].set_title('Model 11: Deep Music Theory (Tonnetz Network)', fontsize=14)
    fig.colorbar(img4, ax=ax[3], pad=0.02)

    img5 = librosa.display.specshow(chroma_sync, y_axis='chroma', ax=ax[4], cmap='coolwarm')
    ax[4].set_title('Model 13: Beat-Synchronized Chords', fontsize=14)
    ax[4].set_xlabel('Beat Frames')
    fig.colorbar(img5, ax=ax[4], pad=0.02)

    vector_image = np.expand_dims(final_vector, axis=0)
    cax = ax[5].imshow(vector_image, aspect='auto', cmap='plasma')
    ax[5].set_title(f"Model 14: Final Hybrid Embedding (Total Dimensions: {len(final_vector)})", fontsize=14, fontweight='bold')
    ax[5].set_xlabel("Array Dimension Index")
    ax[5].set_yticks([]) 
    
    ax[5].axvline(x=1024, color='white', linestyle='--', linewidth=2, label="YAMNet/Librosa Boundary")
    ax[5].legend(loc='upper right')
    fig.colorbar(cax, ax=ax[5], orientation='vertical', pad=0.02)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95], h_pad=4.0)
    
    return fig


# -----------------------------
# Tabs 
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["Find Similar Songs", "Compare Songs", "Playlist Generator", "Displaying Graphs"]
)

# =========================================================
# TAB 1 : FIND SIMILAR SONGS
# =========================================================
with tab1:
    st.header("Find Similar Songs")
    audio_path = None
    
    # NEW: The User Choice Toggle
    search_mode = st.radio(
        "Select Search Focus:",
        ["Overall Hybrid (Recommended)", "Timbre Only", "Music Theory Only", "Progression Only"],
        horizontal=True
    )

    uploaded = st.file_uploader("Upload Song", type=["mp3", "wav"], key="t1_upload")
    st.write("OR")
    audio = audiorecorder("Start Recording", "Stop Recording")

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded.read())
            audio_path = tmp.name
        st.success("Uploaded Audio")
        st.audio(audio_path)

    elif len(audio) > 0:
        rec_path = "recorded.wav"
        audio.export(rec_path, format="wav")
        st.success("Recording finished")
        st.audio(rec_path)

        y, sr = librosa.load(rec_path, sr=22050)
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y))
        y, _ = librosa.effects.trim(y, top_db=25)
        sf.write(rec_path, y, sr)
        audio_path = rec_path

    if audio_path is not None:
        predicted_genre = detect_genre(audio_path)
        st.subheader("Detected Genre / Audio Category")
        st.write(predicted_genre)

        with st.spinner(f"Analyzing song using {search_mode}..."):
            query = get_v14_embedding(audio_path).reshape(1, -1)
            
            # --- THE NEW SEARCH LOGIC ---
            if search_mode == "Overall Hybrid (Recommended)":
                # Use lightning-fast FAISS for the full vector
                distances, indices = index.search(query, 5)
                top_indices = indices[0]
                top_distances = distances[0]
            else:
                # Bypass FAISS and use raw NumPy for targeted feature slicing
                if search_mode == "Timbre Only":
                    q_slice = query[0, :1036]
                    db_slice = features[:, :1036]
                elif search_mode == "Music Theory Only":
                    q_slice = query[0, 1036:1080]
                    db_slice = features[:, 1036:1080]
                else: # Progression Only
                    q_slice = query[0, 1080:]
                    db_slice = features[:, 1080:]

                # Calculate manual Euclidean distance across all 25,000 tracks
                manual_distances = np.linalg.norm(db_slice - q_slice, axis=1)
                
                # Sort and grab the top 5 closest matches
                top_indices = np.argsort(manual_distances)[:5]
                top_distances = manual_distances[top_indices]

        st.subheader(f"Top Similar Songs ({search_mode})")
        for i in range(5):
            raw_filename = filenames[top_indices[i]]
            display_name = track_metadata.get(raw_filename, raw_filename)
            dist = float(top_distances[i])
            
            st.write(f"{i+1}. {display_name}")
            
            # Use the inverse distance formula so manual distances match FAISS output formatting
            similarity_score = 1 / (1 + dist)
            st.write(f"Similarity Score: {round(similarity_score, 3)}")
            
            song_path = get_song_path(raw_filename)
            if os.path.exists(song_path):
                st.audio(song_path)
            
            # Only show the detailed breakdown if they are running a full Hybrid search
            if search_mode == "Overall Hybrid (Recommended)":
                timbre, theory, prog = explain_similarity(query[0], features[top_indices[i]])
                st.write("Similarity Explanation")
                st.write("Timbre similarity:", round(timbre, 3))
                st.write("Music theory similarity:", round(theory, 3))
                st.write("Progression similarity:", round(prog, 3))
            
            st.write("---")

# =========================================================
# TAB 2 : SONG COMPARISON
# =========================================================
with tab2:
    st.header("Compare Two Songs")
    song1 = st.file_uploader("Song A", type=["mp3", "wav"])
    song2 = st.file_uploader("Song B", type=["mp3", "wav"])

    if song1 and song2:
        with tempfile.NamedTemporaryFile(delete=False) as tmp1:
            tmp1.write(song1.read())
            path1 = tmp1.name
        with tempfile.NamedTemporaryFile(delete=False) as tmp2:
            tmp2.write(song2.read())
            path2 = tmp2.name

        st.audio(path1)
        st.audio(path2)

        emb1 = get_v14_embedding(path1)
        emb2 = get_v14_embedding(path2)
        
        similarity = 1 / (1 + np.linalg.norm(emb1 - emb2))

        st.subheader("Overall Similarity")
        st.write(round(similarity, 3))

        timbre, theory, prog = explain_similarity(emb1, emb2)
        st.write("Timbre similarity:", round(timbre, 3))
        st.write("Music theory similarity:", round(theory, 3))
        st.write("Progression similarity:", round(prog, 3))

# =========================================================
# TAB 3 : PLAYLIST GENERATOR
# =========================================================
with tab3:
    st.header("Playlist Generator")
    uploaded = st.file_uploader("Upload seed song", type=["mp3", "wav"], key="t3_upload")

    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded.read())
            path = tmp.name

        st.audio(path)
        query = get_v14_embedding(path).reshape(1, -1)
        distances, indices = index.search(query, 10)

        st.subheader("Recommended Playlist")
        for i in range(10):
            raw_filename = filenames[indices[0][i]]
            # FIX: Get the actual name, fallback to filename if not found
            display_name = track_metadata.get(raw_filename, raw_filename)
            
            st.write(f"{i+1}. {display_name}")
            
            song_path = get_song_path(raw_filename)
            if os.path.exists(song_path):
                st.audio(song_path)

# =========================================================
# TAB 4 : UNDER THE HOOD
# =========================================================
with tab4:
    st.header("Under the Hood: Audio Feature Visualizations")
    st.write("Upload an audio file to see exactly how the AI architecture breaks down the sound before running the similarity search.")
    
    viz_upload = st.file_uploader("Upload a track to analyze", type=["mp3", "wav"], key="viz_upload")
    
    if viz_upload:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(viz_upload.read())
            viz_path = tmp.name
        
        st.audio(viz_path)
        
        with st.spinner("Extracting deep audio features and generating graphs... (This may take a moment)"):
            try:
                fig = generate_visualizations(viz_path)
                st.pyplot(fig)
                plt.close(fig)
            except Exception as e:
                st.error(f"An error occurred during feature extraction: {e}")