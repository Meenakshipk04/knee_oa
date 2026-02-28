import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------
MODEL_PATH = "oa_rf_model.joblib"  # Make sure this exists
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
# GUI UPLOAD FUNCTION
# -----------------------------
def upload_and_predict():
    file_path = filedialog.askopenfilename(
        title="Select MRI .npy file",
        filetypes=[("NumPy Files", "*.npy")]
    )
    if not file_path:
        return
    try:
        result = predict_oa(file_path)
        messagebox.showinfo("Prediction Result", f"OA Prediction: {'OA' if result==1 else 'Healthy'}")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to predict.\n{e}")

# -----------------------------
# GUI SETUP
# -----------------------------
root = tk.Tk()
root.title("OA Prediction Tool")
root.geometry("300x150")

btn = tk.Button(root, text="Upload MRI & Predict OA", command=upload_and_predict, height=3, width=25)
btn.pack(pady=30)

root.mainloop()
