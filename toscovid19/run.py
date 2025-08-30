import os
import librosa
import soundfile as sf
import pandas as pd
from tqdm import tqdm

# Input and output paths
input_dir = "/home/is/dwipraseetyo-a/Datasets/toscovid19/audio"
output_dir = "/home/is/dwipraseetyo-a/Datasets/toscovid19/wavs"
metadata_path = "/home/is/dwipraseetyo-a/Datasets/toscovid19/metadata.csv"

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Metadata list
metadata = []

# Process each file
for filename in tqdm(os.listdir(input_dir)):
    if not filename.lower().endswith(".wav"):
        continue

    input_path = os.path.join(input_dir, filename)
    output_path = os.path.join(output_dir, filename)

    try:
        # Load audio
        y, sr = librosa.load(input_path, sr=16000)

        # Save resampled audio
        sf.write(output_path, y, 16000)

        # Add metadata
        metadata.append({
            "file_path": output_path,
            "label": "cough",
            "split": "train"
        })

    except Exception as e:
        print(f"Error processing {filename}: {e}")

# Save metadata
df = pd.DataFrame(metadata)
df.to_csv(metadata_path, index=False)

print(f"Done. {len(metadata)} files processed.")
