import numpy as np
import faiss
import json
import os
from numpy.linalg import norm
import warnings
warnings.filterwarnings('ignore')


def get_similarity(v1, v2):
    if v1 is None or v2 is None: return 0.0 # Catch missing data safely
    if norm(v1) == 0 or norm(v2) == 0: return 0.0
    sim = np.dot(v1, v2) / (norm(v1) * norm(v2))
    return max(0.0, sim) * 100


def load_feature_dict(model_num):
    try:
        feats = np.load(f"features{model_num}.npy").astype('float32')
        with open(f"filenames{model_num}.json", "r") as f:
            names = json.load(f)
        # os.path.basename ensures "000/000707.mp3" becomes just "000707.mp3"
        return {os.path.basename(names[i]): feats[i] for i in range(len(names))}
    except Exception:
        return {}

print("Loading foundational feature vectors for analysis...")
dict_timbre = load_feature_dict("7")      
dict_theory = load_feature_dict("11")     
dict_progression = load_feature_dict("13")

# Load the base names to pick a query
with open("filenames14.json", "r") as f:
    names_base = json.load(f)

test_idx = 70
query_name = names_base[test_idx]
q_base_name = os.path.basename(query_name)

# 3. Print the Header Table
print("\n" + "="*90)
print(f"SIMILARITY EXPLANATION X-RAY")
print(f"QUERY SONG: {q_base_name}")
print("="*90)
print(f"{'MODEL':<10} | {'MATCH FILE':<15} | {'TIMBRE (M7)':<15} | {'THEORY (M11)':<15} | {'PROGRESSION (M13)':<15}")
print("-" * 90)

models_to_test = ["7", "8", "9", "10", "11", "13", "14_fixed"]


for m in models_to_test:
    try:
        idx = faiss.read_index(f"faiss_index{m}.index")
        feat = np.load(f"features{m}.npy").astype('float32')
        with open(f"filenames{m}.json", "r") as f:
            names = json.load(f)
            
        # Get the top match for this model
        _, I = idx.search(feat[test_idx:test_idx+1], 2)
        match_name = names[I[0][1]]
        m_base_name = os.path.basename(match_name)
        
        # Look up using the clean names
        q_timbre = dict_timbre.get(q_base_name)
        m_timbre = dict_timbre.get(m_base_name)
        
        q_theory = dict_theory.get(q_base_name)
        m_theory = dict_theory.get(m_base_name)
        
        q_progression = dict_progression.get(q_base_name)
        m_progression = dict_progression.get(m_base_name)
        
        # Calculate the scores
        sim_timbre = get_similarity(q_timbre, m_timbre) 
        sim_theory = get_similarity(q_theory, m_theory) 
        sim_prog = get_similarity(q_progression, m_progression) 
        
        # Print the results!
        print(f"Model {m:<5} | {m_base_name:<15} | {sim_timbre:>8.1f}% Match | {sim_theory:>8.1f}% Match | {sim_prog:>8.1f}% Match")
    except Exception as e:
        pass
        
print("="*90)