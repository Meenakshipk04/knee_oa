import os
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# -----------------------------
# PATHS
# -----------------------------
DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"
SAGITTAL_PATH = os.path.join(DATA_PATH, "train", "sagittal")  # use "val" or "test" if needed
OUTPUT_CSV = "ipfp_features_all_patients.csv"

# -----------------------------
# PARAMETERS
# -----------------------------
# ROI tuning (anatomically correct)
x_start_frac = 0.22
x_end_frac   = 0.48
y_start_frac = 0.50
y_end_frac   = 0.78

# -----------------------------
# LOOP THROUGH ALL PATIENTS
# -----------------------------
files = sorted([f for f in os.listdir(SAGITTAL_PATH) if f.endswith('.npy')])

all_features = []

for file in files:
    # Load MRI volume
    volume = np.load(os.path.join(SAGITTAL_PATH, file))
    volume = volume.astype("float32")
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-5)

    # Take middle slice
    mid = volume.shape[0] // 2
    slice_img = volume[mid]
    h, w = slice_img.shape

    # ROI coordinates (slightly up & left)
    shift_up = int(0.03 * h)
    shift_left = int(0.03 * w)

    x_start = int(x_start_frac * w) - shift_left
    x_end   = int(x_end_frac * w) - shift_left
    y_start = int(y_start_frac * h) - shift_up
    y_end   = int(y_end_frac * h) - shift_up

    # Safety clamp
    x_start, x_end = max(0, x_start), min(w, x_end)
    y_start, y_end = max(0, y_start), min(h, y_end)

    roi = slice_img[y_start:y_end, x_start:x_end]

    # -----------------------------
    # FEATURE EXTRACTION
    # -----------------------------
    mean_intensity = np.mean(roi)
    std_intensity  = np.std(roi)

    roi_uint8 = (roi * 255).astype(np.uint8)
    glcm = graycomatrix(roi_uint8, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast     = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity  = graycoprops(glcm, 'homogeneity')[0, 0]

    # -----------------------------
    # SAVE FEATURES
    # -----------------------------
    patient_id = os.path.splitext(file)[0]  # file name without extension
    # You need to assign a label based on OA ground truth (0=healthy, 1=OA)
    # For now, we leave it as -1 (to be updated with labels later)
    label = -1

    all_features.append([patient_id, mean_intensity, std_intensity, contrast, homogeneity, label])

# -----------------------------
# SAVE TO CSV
# -----------------------------
df = pd.DataFrame(all_features, columns=['PatientID', 'Mean', 'Std', 'Contrast', 'Homogeneity', 'Label'])
df.to_csv(OUTPUT_CSV, index=False)
print(f"IPFP features saved for {len(files)} patients to {OUTPUT_CSV}")

# -----------------------------
# OPTIONAL: visualize first patient
# -----------------------------
slice_img = np.load(os.path.join(SAGITTAL_PATH, files[0]))[mid]
slice_img = (slice_img - slice_img.min()) / (slice_img.max() - slice_img.min() + 1e-5)
h, w = slice_img.shape

x_start = int(x_start_frac * w) - shift_left
x_end   = int(x_end_frac * w) - shift_left
y_start = int(y_start_frac * h) - shift_up
y_end   = int(y_end_frac * h) - shift_up

roi = slice_img[y_start:y_end, x_start:x_end]

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].imshow(slice_img, cmap='gray')
rect = patches.Rectangle((x_start, y_start), x_end-x_start, y_end-y_start, linewidth=2, edgecolor='red', facecolor='none')
ax[0].add_patch(rect)
ax[0].set_title("Original Slice + IPFP ROI")
ax[0].axis("off")
ax[1].imshow(roi, cmap='gray')
ax[1].set_title("Extracted IPFP ROI")
ax[1].axis("off")
plt.suptitle("IPFP ROI Visualization (First Patient)")
plt.tight_layout()
plt.show()
