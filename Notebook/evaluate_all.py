import numpy as np
import faiss
import json
import random

print("Loading ground truth...")
with open("ground_truth.json", "r") as f:
    ground_truth = json.load(f)

def get_precision_at_k(index, all_features, all_names, k=5, num_queries=100):
    precision_scores = []
    valid_indices = [i for i, name in enumerate(all_names) if ground_truth.get(name) != "Unknown"]
    sample_indices = random.sample(valid_indices, min(num_queries, len(valid_indices)))

    for i in sample_indices:
        query_name = all_names[i]
        query_genre = ground_truth[query_name]
        D, I = index.search(all_features[i:i+1], k + 1)
        
        matches = sum(1 for n_idx in I[0][1:] if ground_truth.get(all_names[n_idx]) == query_genre)
        precision_scores.append(matches / k)
        
    return np.mean(precision_scores) * 100

models_to_test = ["7", "8", "9", "10", "11", "13", "14_fixed"]
results = {}

print("\nEvaluating Models...")
for m in models_to_test:
    try:
        feat = np.load(f"features{m}.npy").astype('float32')
        idx = faiss.read_index(f"faiss_index{m}.index")
        with open(f"filenames{m}.json", "r") as f:
            names = json.load(f)
            
        score = get_precision_at_k(idx, feat, names)
        results[m] = score
        print(f"Model {m} processed successfully.")
    except Exception as e:
        print(f"Skipping Model {m} (Files not found or error: {e})")

#  the Final Research Table
print("\n" + "="*55)
print(f"{'MODEL ARCHITECTURE':<25} | {'P@5 (%)':<8} | {'NET VARIANCE':<12}")
print("="*55)

baseline_score = results.get("7", 0)

for m in models_to_test: # Iterate through the list to maintain order
    if m not in results:
        continue
        
    score = results[m]
    if m == "7":
        variance = "Baseline"
    else:
        diff = score - baseline_score
        variance = f"{diff:+.2f}%"
        
    
    name_map = {
        "7": "M7 (Timbre Only)", 
        "8": "M8 (Harmony Only)", 
        "9": "M9 (Hybrid 7+8)", 
        "10": "M10 (Adv. Harmony/Rhythm)",
        "11": "M11 (Music Theory)", 
        "13": "M13 (Progression)", 
        "14": "M14 (Full Hybrid)"
    }
    
    print(f"{name_map.get(m, f'Model {m}'):<25} | {score:>7.2f}% | {variance:>12}")
print("="*55)