import numpy as np
import faiss
import json
import random

# 1. Load the Ground Truth you just created
print("Loading ground truth...")
with open("ground_truth.json", "r") as f:
    ground_truth = json.load(f)

# 2. Load Models (Adjust filenames if yours are different, e.g., features10.npy)
def load_model_data(feat_file, index_file, name_file):
    print(f"Loading {index_file}...")
    feats = np.load(feat_file).astype('float32')
    idx = faiss.read_index(index_file)
    with open(name_file, "r") as f:
        names = json.load(f)
    return feats, idx, names

# --- Load Baseline (Model 7) ---
feat_7, idx_7, names_7 = load_model_data("features7.npy", "faiss_index7.index", "filenames7.json")

# --- Load Final Hybrid (Change '14' to '10' or '13' if needed) ---
feat_final, idx_final, names_final = load_model_data("features14.npy", "faiss_index14.index", "filenames14.json")

def get_precision_at_k(index, all_features, all_names, k=5, num_queries=100):
    precision_scores = []
    
    # Get a random sample of songs that actually have a genre label
    valid_indices = [i for i, name in enumerate(all_names) if ground_truth.get(name) != "Unknown"]
    sample_indices = random.sample(valid_indices, min(num_queries, len(valid_indices)))

    for i in sample_indices:
        query_name = all_names[i]
        query_genre = ground_truth[query_name]
        
        # Search FAISS (k+1 because the top result is the query itself)
        D, I = index.search(all_features[i:i+1], k + 1)
        
        neighbors_indices = I[0][1:] # Skip the first one
        matches = 0
        
        for n_idx in neighbors_indices:
            neighbor_name = all_names[n_idx]
            if ground_truth.get(neighbor_name) == query_genre:
                matches += 1
        
        precision_scores.append(matches / k)
        
    return np.mean(precision_scores) * 100

# 3. Run Evaluation
print("\nRunning Comparative Analysis (Precision@5)...")
score_7 = get_precision_at_k(idx_7, feat_7, names_7)
score_final = get_precision_at_k(idx_final, feat_final, names_final)

print(f"\n" + "="*30)
print(f"RESULTS FOR RESEARCH PAPER")
print(f"="*30)
print(f"Baseline (Model 7 - Timbre Only): {score_7:.2f}%")
print(f"Proposed (Hybrid Model)        : {score_final:.2f}%")
print(f"Net Accuracy Gain              : {score_final - score_7:.2f}%")
print(f"="*30)