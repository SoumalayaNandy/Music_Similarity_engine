import os
import numpy as np
import faiss
import json
from tqdm import tqdm
from feature_extractor13 import extract_progression_embedding


DATASET_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_small\fma_small"

features = []
filenames = []


for root, dirs, files in os.walk(DATASET_PATH):

    for file in tqdm(files):

        if file.endswith(".mp3"):

            path = os.path.join(root, file)

            try:

                emb = extract_progression_embedding(path)

                features.append(emb)

                filenames.append(os.path.relpath(path, DATASET_PATH))

            except:
                pass


features = np.array(features).astype("float32")

print("Feature shape:", features.shape)

np.save("features13.npy", features)

with open("filenames13.json", "w") as f:
    json.dump(filenames, f)


# -------- FAISS INDEX --------

dimension = features.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(features)

faiss.write_index(index, "faiss_index13.index")

print("Version 13 progression database built")