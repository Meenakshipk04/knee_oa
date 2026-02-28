import pandas as pd
import os

# -----------------------------
# PATHS
# -----------------------------
features_csv = r"C:\Users\HP\Desktop\final\ipfp_features_all_patients.csv"
labels_csv   = r"C:\Users\HP\Desktop\final\MRNet-v1.0\train-abnormal.csv"  # your labels CSV
output_csv   = r"C:\Users\HP\Desktop\final\ipfp_features_all_patients_labeled_clean.csv"

# -----------------------------
# LOAD FEATURES
# -----------------------------
df = pd.read_csv(features_csv)

# -----------------------------
# LOAD LABELS (no header in CSV)
# -----------------------------
labels_df = pd.read_csv(labels_csv, header=None, names=['PatientID', 'Label'])
print("First 5 rows of labels CSV:")
print(labels_df.head())

# -----------------------------
# MERGE FEATURES + LABELS
# -----------------------------
df_labeled = df.merge(labels_df, on='PatientID', how='left')

# -----------------------------
# CLEAN COLUMNS
# -----------------------------
if 'Label_x' in df_labeled.columns and 'Label_y' in df_labeled.columns:
    df_labeled = df_labeled.drop(columns=['Label_x'])
    df_labeled.rename(columns={'Label_y': 'Label'}, inplace=True)

# -----------------------------
# SAVE CLEAN LABELED CSV
# -----------------------------
df_labeled.to_csv(output_csv, index=False)
print(f"Clean labeled CSV saved to {output_csv}")
print(df_labeled.head())
