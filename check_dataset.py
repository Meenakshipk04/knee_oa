import numpy as np
import os

DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"

sagittal_path = os.path.join(DATA_PATH, "train", "sagittal")

files = os.listdir(sagittal_path)
print("Total sagittal files:", len(files))

sample = np.load(os.path.join(sagittal_path, files[0]))
print("Sample shape:", sample.shape)
