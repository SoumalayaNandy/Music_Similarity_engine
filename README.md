# MusicAI Platform

A modular, deep learning-powered Music Similarity and Recommendation Engine built with Streamlit, TensorFlow, and FAISS. The platform extracts multi-dimensional audio feature embeddings (Timbre, Harmony, Deep Music Theory, and Beat-Synchronized Chord Progressions) from audio files or live recordings, allowing users to find similar tracks, compare audio profiles, and auto-generate playlists using the Free Music Archive (FMA) dataset.

---

##  Architectural Feature Vector Map

The framework maps input audio files into a unified **1176-dimensional hybrid feature vector space** optimized for structural, musicological, and perceptual similarity:

| Model Layer / Feature Class | Extraction Engine | Target Dimension Slice | Core Representational Characteristics |
| :--- | :--- | :--- | :--- |
| **Model 7: Deep Timbre Foundation** | `YAMNet` (TF-Hub) | `[0 : 1024]` | Frame-level acoustic environments, instrument timbres, and semantic textures (mean-pooled). |
| **Model 8: Harmonic Chroma** | `Librosa` | `[1024 : 1036]` | 12-dimensional normalized pitch class profile (`chroma_stft`) extracted from the isolated harmonic component. |
| **Model 11: Deep Music Theory** | `Librosa` | `[1036 : 1080]` | 44 dimensions mapping pitch classes (12), chord variances (12), octave energy bands (8), and normalized key profiles (12). |
| **Model 13: Chord Progression** | `Librosa` | `[1080 : 1176]` | 96 dimensions capturing tempo-synchronized chord movements across 8 sequential temporal blocks (8 blocks × 12 pitches). |

---

##  Repository File Structure

```text
├── app_v14_full.py             # Streamlit Multitab Web Dashboard Application
├── build_database14.py         # Unified end-to-end database pipeline builder 
├── feature_extractor71.py      # Extracts 1024-dim YAMNet deep semantic embeddings
├── feature_extractor8.py       # Extracts 12-dim harmonic pitch chroma vectors
├── feature_extractor11.py      # Extracts 44-dim structural music theory profiles
├── feature_extractor13.py      # Extracts 96-dim beat-synchronized chord progression sequences
├── build_ground_truth.py       # Maps raw FMA metadata to filenames for validation
├── requirements.txt            # Operational python dependency manifests
└── README.md                   # System configuration & architectural documentation