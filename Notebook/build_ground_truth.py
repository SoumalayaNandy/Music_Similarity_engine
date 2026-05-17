import pandas as pd
import json
import os


try:
    with open("filenames7.json", "r") as f:
        filenames = json.load(f)
except FileNotFoundError:
    print("Error: Could not find filenames7.json. Make sure you are in the right directory.")
    exit()


METADATA_PATH = r"C:\Users\TonyRedgrave\Downloads\Study\music_similarity_project\Data\fma_metadata\fma_metadata\tracks.csv" 

print("Loading FMA metadata... (This might take a few seconds)")

tracks = pd.read_csv(METADATA_PATH, index_col=0, header=[0, 1])


genres = tracks['track']['genre_top']

ground_truth = {}
unknown_count = 0


print("Mapping genres to your audio files...")
for filename in filenames:
  
    base_name = os.path.basename(filename)
    try:
        track_id = int(base_name.replace(".mp3", ""))
    except ValueError:
        continue 

    
    try:
        genre = genres.loc[track_id]
        if pd.isna(genre):
            genre = "Unknown"
            unknown_count += 1
    except KeyError:
        genre = "Unknown"
        unknown_count += 1

    ground_truth[filename] = str(genre)

with open("ground_truth.json", "w") as f:
    json.dump(ground_truth, f)

print(f"\nSuccess! Mapped {len(ground_truth)} songs.")
print(f"Saved to 'ground_truth.json'.")
if unknown_count > 0:
    print(f"Note: {unknown_count} songs had no official genre label in FMA.")