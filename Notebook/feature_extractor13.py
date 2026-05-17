import numpy as np
import librosa


def extract_progression_embedding(file_path):

    # load audio
    y, sr = librosa.load(file_path, sr=22050)

    # compute chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    # beat tracking
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)

    # beat synchronized chroma
    chroma_sync = librosa.util.sync(chroma, beats)

    # number of progression segments
    segments = 8

    frames = chroma_sync.shape[1]

    step = max(1, frames // segments)

    progression_vector = []

    for i in range(segments):

        start = i * step
        end = min((i + 1) * step, frames)

        segment = chroma_sync[:, start:end]

        if segment.shape[1] == 0:
            vec = np.zeros(12)
        else:
            vec = np.mean(segment, axis=1)

        progression_vector.append(vec)

    progression_vector = np.concatenate(progression_vector)

    # normalize
    progression_vector = progression_vector / (np.linalg.norm(progression_vector) + 1e-10)

    return progression_vector.astype("float32")