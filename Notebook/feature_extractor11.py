import numpy as np
import librosa


def extract_music_theory_embedding(file_path):

    # load audio
    y, sr = librosa.load(file_path, sr=22050)

    # -------- NOTES (Pitch Classes) --------
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    note_vector = np.mean(chroma, axis=1)   # 12 dims

    # -------- CHORD STRENGTH --------
    chord_vector = np.std(chroma, axis=1)   # 12 dims

    # -------- OCTAVE ENERGY --------
    spec = np.abs(librosa.stft(y))

    freqs = librosa.fft_frequencies(sr=sr)

    octave_ranges = [
        (32,64),
        (64,128),
        (128,256),
        (256,512),
        (512,1024),
        (1024,2048),
        (2048,4096),
        (4096,8192)
    ]

    octave_bins = []

    for low, high in octave_ranges:

        idx = np.where((freqs >= low) & (freqs < high))[0]

        if len(idx) > 0:
            energy = np.mean(spec[idx])
        else:
            energy = 0

        octave_bins.append(energy)

    octave_vector = np.array(octave_bins)   # 8 dims

    # -------- KEY PROFILE --------
    key_vector = note_vector / (np.sum(note_vector) + 1e-6)

    # -------- FINAL EMBEDDING --------
    embedding = np.concatenate([
        note_vector,
        chord_vector,
        octave_vector,
        key_vector
    ])

    embedding = embedding / (np.linalg.norm(embedding) + 1e-10)

    return embedding.astype("float32")