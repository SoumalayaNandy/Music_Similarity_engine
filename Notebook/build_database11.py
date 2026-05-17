import os
import numpy as np
import faiss
import json
from tqdm import tqdm
from feature_extractor11 import extract_music_theory_embedding


DATASET_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_small\fma_small"

features = []
filenames = []


for root, dirs, files in os.walk(DATASET_PATH):

    for file in tqdm(files):

        if file.endswith(".mp3"):

            path = os.path.join(root, file)

            try:

                emb = extract_music_theory_embedding(path)

                features.append(emb)

                filenames.append(os.path.relpath(path, DATASET_PATH))

            except:
                pass


features = np.array(features).astype("float32")

print("Feature shape:", features.shape)


np.save("features11.npy", features)

with open("filenames11.json", "w") as f:
    json.dump(filenames, f)


# -------- FAISS INDEX --------

dimension = features.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(features)

faiss.write_index(index, "faiss_index11.index")

print("Version 11 database built successfully")