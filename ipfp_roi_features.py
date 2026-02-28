import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from skimage.feature import graycomatrix, graycoprops

# -----------------------------
# PATHS
# -----------------------------
DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"
SAGITTAL_PATH = os.path.join(DATA_PATH, "train", "sagittal")

# -----------------------------
# LOAD MRI
# -----------------------------
files = sorted(os.listdir(SAGITTAL_PATH))
volume = np.load(os.path.join(SAGITTAL_PATH, files[10]))

volume = volume.astype("float32")
volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-5)

# Middle slice
mid = volume.shape[0] // 2
slice_img = volume[mid]

# -----------------------------
# IPFP ROI (SHIFTED LEFT & UP)
# -----------------------------
h, w = slice_img.shape

x_start = int(0.22 * w)
x_end   = int(0.48 * w)

y_start = int(0.50 * h)
y_end   = int(0.78 * h)

roi = slice_img[y_start:y_end, x_start:x_end]

# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
mean_intensity = np.mean(roi)
std_intensity = np.std(roi)

# GLCM texture
roi_uint8 = (roi * 255).astype(np.uint8)
glcm = graycomatrix(roi_uint8, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

contrast = graycoprops(glcm, 'contrast')[0, 0]
homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

print("IPFP Quantitative Features:")
print(f"Mean Intensity   : {mean_intensity:.4f}")
print(f"Std Deviation    : {std_intensity:.4f}")
print(f"GLCM Contrast   : {contrast:.4f}")
print(f"GLCM Homogeneity: {homogeneity:.4f}")

# -----------------------------
# VISUALIZATION
# -----------------------------
fig, ax = plt.subplots(1, 2, figsize=(9, 4))

ax[0].imshow(slice_img, cmap="gray")
rect = patches.Rectangle(
    (x_start, y_start),
    x_end - x_start,
    y_end - y_start,
    linewidth=2,
    edgecolor="red",
    facecolor="none"
)
ax[0].add_patch(rect)
ax[0].set_title("Original Slice + IPFP ROI")
ax[0].axis("off")

ax[1].imshow(roi, cmap="gray")
ax[1].set_title("Extracted IPFP ROI")
ax[1].axis("off")

plt.suptitle("Infrapatellar Fat Pad (IPFP) ROI & Feature Analysis")
plt.tight_layout()
plt.show()
