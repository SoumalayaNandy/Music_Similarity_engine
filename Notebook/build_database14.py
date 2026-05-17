import numpy as np
import faiss
import json

print("Loading embeddings from V9, V11, V13...")

features9 = np.load("features9.npy")
features11 = np.load("features11.npy")
features13 = np.load("features13.npy")

print("V9 shape:",features9.shape)
print("V11 shape:",features11.shape)
print("V13 shape:",features13.shape)

# combine all embeddings
features14 = np.hstack((features9,features11,features13)).astype("float32")

print("Combined embedding shape:",features14.shape)

np.save("features14.npy",features14)

# reuse filenames
with open("filenames9.json","r") as f:
    filenames = json.load(f)

with open("filenames14.json","w") as f:
    json.dump(filenames,f)

# build FAISS index
dimension = features14.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(features14)

faiss.write_index(index,"faiss_index14.index")

print("Version 14 super database built successfully")