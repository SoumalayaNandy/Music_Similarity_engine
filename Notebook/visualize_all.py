import numpy as np
import faiss
import json
import librosa
import os
import warnings
warnings.filterwarnings('ignore')


DATASET_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_small\fma_small"

with open("ground_truth.json", "r") as f:
    gt = json.load(f)

def analyze_musical_traits(filename):
   
    clean_name = os.path.basename(filename) # Makes sure we just have the file name
    subfolder = clean_name[:3] # Grabs the first 3 digits for the folder name
    
    
    path = os.path.join(DATASET_PATH, subfolder, clean_name)
    
    y, sr = librosa.load(path, sr=22050, duration=30)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = round(float(np.asarray(tempo).item()), 1)
    
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    dominant_note = notes[np.argmax(np.mean(chroma, axis=1))]
    return bpm, dominant_note

with open("filenames14.json", "r") as f:
    names_base = json.load(f)

test_idx = 42 # Change this to test different songs!
query_name = names_base[test_idx]
q_bpm, q_key = analyze_musical_traits(query_name)

print("="*75)
print(f"QUERY: {query_name} | Genre: {gt.get(query_name, 'Unknown')} | {q_bpm} BPM | Key: {q_key}")
print("="*75)
print(f"{'MODEL':<10} | {'MATCH GENRE':<12} | {'MATCH BPM':<10} | {'BPM DIFFERENCE (NET DECREASE)':<25}")
print("-" * 75)

# Added "10" to the list here as well
models_to_test = ["7", "8", "9", "10", "11", "13", "14_fixed"]

for m in models_to_test:
    try:
        feat = np.load(f"features{m}.npy").astype('float32')
        idx = faiss.read_index(f"faiss_index{m}.index")
        with open(f"filenames{m}.json", "r") as f:
            names = json.load(f)
            
        _, I = idx.search(feat[test_idx:test_idx+1], 2)
        match_name = names[I[0][1]]
        m_bpm, m_key = analyze_musical_traits(match_name)
        
        bpm_diff = abs(q_bpm - m_bpm)
        genre = gt.get(match_name, "Unknown")
        
        print(f"Model {m:<5} | {genre:<12} | {m_bpm:<6} BPM | \u0394 {bpm_diff:.1f} BPM (Key: {m_key})")
    except Exception:
        pass 
print("="*75)