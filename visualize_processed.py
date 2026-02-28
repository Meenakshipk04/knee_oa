import numpy as np
import matplotlib.pyplot as plt
import os

PROCESSED_PATH = r"C:\Users\HP\Desktop\final\processed"

data = np.load(os.path.join(PROCESSED_PATH, "sample_processed.npy"))

plt.figure(figsize=(10, 4))

for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(data[i], cmap="gray")
    plt.axis("off")
    plt.title(f"Slice {i+1}")

plt.suptitle("Preprocessed Sagittal MRI Slices")
plt.show()
