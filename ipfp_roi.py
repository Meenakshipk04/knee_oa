import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# -----------------------------
# PATHS
# -----------------------------
DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"
SAGITTAL_PATH = os.path.join(DATA_PATH, "train", "sagittal")

# -----------------------------
# LOAD MRI VOLUME (safe)
# -----------------------------
files = sorted(os.listdir(SAGITTAL_PATH))
file = files[10]  # fixed index for reproducibility
volume = np.load(os.path.join(SAGITTAL_PATH, file))

# -----------------------------
# NORMALIZATION
# -----------------------------
volume = volume.astype("float32")
volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-5)

# -----------------------------
# MIDDLE SAGITTAL SLICE
# -----------------------------
mid = volume.shape[0] // 2
slice_img = volume[mid]

# -----------------------------
# IPFP ROI (HEURISTIC)
# -----------------------------
# -----------------------------
# IPFP ROI (HEURISTIC)
# -----------------------------
# -----------------------------
# IPFP ROI (HEURISTIC)
# -----------------------------
# -----------------------------
# IPFP ROI (SHIFTED SLIGHTLY UP & LEFT)
# -----------------------------
# -----------------------------
# IPFP ROI (SLIGHTLY MORE UP & LEFT)
# -----------------------------
h, w = slice_img.shape

# Shift amounts
shift_up   = int(0.03 * h)   # 3% upward
shift_left = int(0.03 * w)   # 3% to the left

x_start = int(0.22 * w) - shift_left
x_end   = int(0.48 * w) - shift_left

y_start = int(0.50 * h) - shift_up
y_end   = int(0.78 * h) - shift_up

# Safety clamp
x_start, x_end = max(0, x_start), min(w, x_end)
y_start, y_end = max(0, y_start), min(h, y_end)

roi = slice_img[y_start:y_end, x_start:x_end]


# -----------------------------
# VISUALIZATION
# -----------------------------
fig, ax = plt.subplots(1, 2, figsize=(9, 4))

# Original + ROI box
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
ax[0].set_title("Original Sagittal Slice + IPFP ROI")
ax[0].axis("off")

# Cropped ROI
ax[1].imshow(roi, cmap="gray")
ax[1].set_title("Extracted IPFP ROI")
ax[1].axis("off")

plt.suptitle("Infrapatellar Fat Pad (IPFP) ROI Analysis")
plt.tight_layout()
plt.show()
