import numpy as np
import faiss
import json

INDEX_FILE = "faiss_index9.index"
FEATURES_FILE = "features9.npy"
FILENAMES_FILE = "filenames9.json"

print("Loading feature files...")

# load embeddings from model 7 and model 8
features7 = np.load("features7.npy")
features8 = np.load("features8.npy")

print("Model 7 shape:", features7.shape)
print("Model 8 shape:", features8.shape)

# check that both models processed the same number of songs
if features7.shape[0] != features8.shape[0]:
    raise ValueError("Mismatch in number of songs between Model 7 and Model 8")

# combine embeddings
hybrid_features = np.hstack((features7, features8)).astype("float32")

print("Hybrid feature shape:", hybrid_features.shape)

# build FAISS index
dimension = hybrid_features.shape[1]
index = faiss.IndexFlatL2(dimension)

index.add(hybrid_features)

# save FAISS index
faiss.write_index(index, INDEX_FILE)

# save hybrid feature matrix
np.save(FEATURES_FILE, hybrid_features)

# reuse filenames from model 7
with open("filenames7.json", "r") as f:
    filenames = json.load(f)

# save filenames again for hybrid model
with open(FILENAMES_FILE, "w") as f:
    json.dump(filenames, f)

print("Hybrid FAISS index built successfully")
print("Final embedding shape:", hybrid_features.shape)