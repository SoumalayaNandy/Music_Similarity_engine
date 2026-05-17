import numpy as np
import faiss
import json
from sklearn.preprocessing import normalize

print("Loading original feature vectors...")
feat7 = np.load("features7.npy").astype('float32')   # YAMNet Timbre
feat11 = np.load("features11.npy").astype('float32') # Librosa Theory
feat13 = np.load("features13.npy").astype('float32') # Librosa Progression

print("Step 1: Normalizing feature sets independently...")
# This ensures a loud guitar doesn't mathematically overwrite a quiet guitar
feat7_norm = normalize(feat7, norm='l2', axis=1)
feat11_norm = normalize(feat11, norm='l2', axis=1)
feat13_norm = normalize(feat13, norm='l2', axis=1)

print("Step 2: Applying Feature Weights (The Fix)...")
# Here is where we balance the election! 
# We multiply the smaller theory arrays by 5 to give them equal gravity to the 1024 YAMNet dimensions.
weight_timbre = 1.0
weight_theory = 5.0  
weight_prog = 5.0    

feat7_weighted = feat7_norm * weight_timbre
feat11_weighted = feat11_norm * weight_theory
feat13_weighted = feat13_norm * weight_prog

print("Step 3: Building the Recalibrated Model 14...")
# Glue them together horizontally
feat14_fixed = np.concatenate((feat7_weighted, feat11_weighted, feat13_weighted), axis=1)

# Build the new FAISS Index
dimension = feat14_fixed.shape[1]
index14_fixed = faiss.IndexFlatL2(dimension)
index14_fixed.add(feat14_fixed)

print("Step 4: Saving the new files...")
np.save("features14_fixed.npy", feat14_fixed)
faiss.write_index(index14_fixed, "faiss_index14_fixed.index")

# Copy the filenames list
with open("filenames7.json", "r") as f:
    filenames = json.load(f)
with open("filenames14_fixed.json", "w") as f:
    json.dump(filenames, f)

print("\nSUCCESS: 'faiss_index14_fixed.index' and 'features14_fixed.npy' have been created!")