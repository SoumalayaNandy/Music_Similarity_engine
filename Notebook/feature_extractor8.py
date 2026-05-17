import numpy as np
import librosa

def extract_harmonic_embedding(file_path):

    # Load audio
    y, sr = librosa.load(file_path, sr=22050, mono=True)

    # Separate harmonic component (removes percussion)
    y_harmonic = librosa.effects.harmonic(y)

    # Extract chroma features (12 pitch classes)
    chroma = librosa.feature.chroma_stft(y=y_harmonic, sr=sr)

    # Average chroma across time
    chroma_mean = np.mean(chroma, axis=1)

    # Normalize the vector
    norm = np.linalg.norm(chroma_mean)
    if norm > 0:
        chroma_mean = chroma_mean / norm

    return chroma_mean.astype("float32")