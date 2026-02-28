import numpy as np
import os

DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"
SAVE_PATH = r"C:\Users\HP\Desktop\final\processed"

os.makedirs(SAVE_PATH, exist_ok=True)

sagittal_path = os.path.join(DATA_PATH, "train", "sagittal")
files = os.listdir(sagittal_path)

def preprocess(volume):
    volume = volume.astype("float32")
    volume = (volume - volume.min()) / (volume.max() - volume.min())
    mid = volume.shape[0] // 2
    return volume[mid-5:mid+5]  # 10 slices

sample = np.load(os.path.join(sagittal_path, files[0]))
processed = preprocess(sample)

np.save(os.path.join(SAVE_PATH, "sample_processed.npy"), processed)

print("Processed shape:", processed.shape)
