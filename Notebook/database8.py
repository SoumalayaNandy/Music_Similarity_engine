import os
import numpy as np
import faiss
import json
from feature_extractor8 import extract_harmonic_embedding

# Dataset path
DATASET_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_small\fma_small"

INDEX_FILE = "faiss_index8.index"
FEATURES_FILE = "features8.npy"
FILENAMES_FILE = "filenames8.json"

embeddings = []
filenames = []

print("Starting harmonic embedding extraction...\n")

for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if file.endswith(".mp3"):

            path = os.path.join(root, file)

            try:

                embedding = extract_harmonic_embedding(path)

                embeddings.append(embedding)
                filenames.append(file)

                if len(embeddings) % 100 == 0:
                    print(f"Processed {len(embeddings)} songs...")

            except Exception as e:
                print("Error processing", file, e)

# safety check
if len(embeddings) == 0:
    print("No embeddings created.")
    exit()

embeddings = np.array(embeddings).astype("float32")

print("\nBuilding FAISS index...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# save index
faiss.write_index(index, INDEX_FILE)

# save embeddings
np.save(FEATURES_FILE, embeddings)

# save filenames
with open(FILENAMES_FILE, "w") as f:
    json.dump(filenames, f)

print("\nHarmonic FAISS index built successfully.")
print("Embeddings shape:", embeddings.shape)