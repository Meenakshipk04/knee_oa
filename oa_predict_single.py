import numpy as np
from skimage.feature import graycomatrix, graycoprops
import joblib
import os

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------
MODEL_PATH = "oa_rf_model.joblib"  # your trained RF model
clf = joblib.load(MODEL_PATH)

# -----------------------------
# IPFP ROI PARAMETERS
# -----------------------------
x_start_frac = 0.22
x_end_frac   = 0.48
y_start_frac = 0.50
y_end_frac   = 0.78
shift_up = 0.03
shift_left = 0.03

# -----------------------------
# FEATURE EXTRACTION FUNCTION
# -----------------------------
def extract_ipfp_features(volume):
    volume = volume.astype("float32")
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-5)

    mid = volume.shape[0] // 2
    slice_img = volume[mid]
    h, w = slice_img.shape

    x_start = int(x_start_frac * w) - int(shift_left * w)
    x_end   = int(x_end_frac * w) - int(shift_left * w)
    y_start = int(y_start_frac * h) - int(shift_up * h)
    y_end   = int(y_end_frac * h) - int(shift_up * h)

    roi = slice_img[y_start:y_end, x_start:x_end]

    mean_intensity = np.mean(roi)
    std_intensity = np.std(roi)
    roi_uint8 = (roi * 255).astype(np.uint8)
    glcm = graycomatrix(roi_uint8, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    return [mean_intensity, std_intensity, contrast, homogeneity]

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_oa(volume_file):
    volume = np.load(volume_file)
    features = extract_ipfp_features(volume)
    prediction = clf.predict([features])[0]
    return prediction

# -----------------------------
# MAIN CODE
# -----------------------------
if __name__ == "__main__":
    # Ask user for MRI file
    file_path = input("Enter the path of the MRI .npy file: ").strip()

    if not os.path.exists(file_path):
        print("File does not exist. Check the path and try again.")
    else:
        result = predict_oa(file_path)
        print(f"OA Prediction for {os.path.basename(file_path)}: {'OA' if result==1 else 'Healthy'}")
