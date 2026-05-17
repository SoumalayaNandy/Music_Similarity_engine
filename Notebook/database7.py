import os
import numpy as np
import faiss
import json
from feature_extractor71 import extract_embedding

# Dataset path
DATASET_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_small\fma_small"

# Output files
INDEX_FILE = "faiss_index7.index"
FEATURES_FILE = "features7.npy"
FILENAMES_FILE = "filenames7.json"

embeddings = []
filenames = []

print("Starting full embedding extraction...\n")

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:

        if file.endswith(".mp3"):

            path = os.path.join(root, file)

            try:
                embedding = extract_embedding(path)

                embeddings.append(embedding)
                filenames.append(file)

                # progress indicator
                if len(embeddings) % 50 == 0:
                    print(f"Processed {len(embeddings)} songs...")

            except Exception as e:
                print("Error processing", file, e)

# safety check
if len(embeddings) == 0:
    print("No embeddings created. Check dataset path.")
    exit()

print("\nAll songs processed.")
print("Total songs:", len(embeddings))

# convert to numpy matrix
embeddings = np.array(embeddings).astype("float32")

print("\nBuilding FAISS index...")

dimension = embeddings.shape[1]

# exact nearest neighbor index
index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

# save index
faiss.write_index(index, INDEX_FILE)

# save embeddings
np.save(FEATURES_FILE, embeddings)

# save filenames
with open(FILENAMES_FILE, "w") as f:
    json.dump(filenames, f)

print("\nFAISS index built successfully.")
print("Embeddings shape:", embeddings.shape)