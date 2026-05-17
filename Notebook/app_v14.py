import streamlit as st
import numpy as np
import faiss
import json
import tempfile

from feature_extractor71 import extract_embedding
from feature_extractor8 import extract_harmonic_embedding
from feature_extractor11 import extract_music_theory_embedding
from feature_extractor13 import extract_progression_embedding


st.title("MusicAI Version 14 — Unified Music Similarity Engine")


@st.cache_resource
def load_database():

    index = faiss.read_index("faiss_index14.index")

    features = np.load("features14.npy")

    with open("filenames14.json") as f:
        filenames = json.load(f)

    return index, features, filenames


index, features, filenames = load_database()


uploaded_file = st.file_uploader("Upload a song", type=["mp3","wav"])


if uploaded_file:

    st.write("Processing song...")

    with tempfile.NamedTemporaryFile(delete=False) as tmp:

        tmp.write(uploaded_file.read())

        path = tmp.name


    # -------- V7 --------
    emb7 = extract_embedding(path)

    # -------- V8 --------
    emb8 = extract_harmonic_embedding(path)

    # -------- V9 --------
    emb9 = np.hstack((emb7,emb8))

    # -------- V11 --------
    emb11 = extract_music_theory_embedding(path)

    # -------- V13 --------
    emb13 = extract_progression_embedding(path)

    # -------- V14 --------
    query_embedding = np.hstack((emb9,emb11,emb13)).astype("float32")

    query_embedding = query_embedding.reshape(1,-1)


    st.write("Searching similar songs...")

    k = 5

    distances, indices = index.search(query_embedding,k)


    st.subheader("Top Similar Songs")

    for i in range(k):

        song = filenames[indices[0][i]]

        score = float(distances[0][i])

        st.write(f"{i+1}. {song}")

        st.write(f"Distance: {score}")

        st.write("---")