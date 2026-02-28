import numpy as np
import os
import matplotlib.pyplot as plt

DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"
sagittal_path = os.path.join(DATA_PATH, "train", "sagittal")

file = os.listdir(sagittal_path)[0]
volume = np.load(os.path.join(sagittal_path, file))

slice_idx = volume.shape[0] // 2
plt.imshow(volume[slice_idx], cmap="gray")
plt.title("Middle Sagittal Slice")
plt.axis("off")
plt.show()
