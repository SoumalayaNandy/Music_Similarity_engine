import os
import numpy as np
import librosa
import faiss
import json

# Dataset path
DATASET_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_small\fma_small"

print("Loading Model7 and Model8 embeddings...")

features7 = np.load("features7.npy")
features8 = np.load("features8.npy")

with open("filenames7.json", "r") as f:
    filenames = json.load(f)

tonnetz_features = []
rhythm_features = []

song_index = 0

print("Computing Tonnetz and Rhythm features...\n")

for root, dirs, files in os.walk(DATASET_PATH):

    files.sort()   # maintain consistent ordering

    for file in files:

        if file.endswith(".mp3"):

            path = os.path.join(root, file)

            try:

                # Load only first 30 seconds for speed
                y, sr = librosa.load(path, sr=22050, mono=True, duration=30)

                # ---------------- Harmonic component ----------------
                y_harmonic = librosa.effects.harmonic(y)

                # ---------------- Tonnetz ----------------
                tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)
                tonnetz_mean = np.mean(tonnetz, axis=1)

                if tonnetz_mean.shape != (6,):
                    tonnetz_mean = np.zeros(6, dtype="float32")

                # ---------------- Rhythm features ----------------
                tempo, beats = librosa.beat.beat_track(y=y, sr=sr)

                tempo = float(np.asarray(tempo).item())

                onset_env = librosa.onset.onset_strength(y=y, sr=sr)

                onset_mean = float(np.mean(onset_env))
                onset_std = float(np.std(onset_env))

                rhythm = np.array(
                    [tempo, onset_mean, onset_std],
                    dtype="float32"
                )

                tonnetz_features.append(tonnetz_mean)
                rhythm_features.append(rhythm)

                song_index += 1

                if song_index % 50 == 0:
                    print(f"Processed {song_index} songs")

            except Exception as e:

                print("Error processing", file, e)

# Convert to numpy arrays
tonnetz_features = np.array(tonnetz_features, dtype="float32")
rhythm_features = np.array(rhythm_features, dtype="float32")

print("\nCombining all features...")

advanced_features = np.hstack(
    (
        features7,
        features8,
        tonnetz_features,
        rhythm_features
    )
).astype("float32")

print("Final embedding shape:", advanced_features.shape)

# ---------------- Build FAISS Index ----------------
print("\nBuilding FAISS index...")

dimension = advanced_features.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(advanced_features)

faiss.write_index(index, "faiss_index10.index")

np.save("features10.npy", advanced_features)

with open("filenames10.json", "w") as f:
    json.dump(filenames, f)

print("\nAdvanced Model 10 index built successfully.")