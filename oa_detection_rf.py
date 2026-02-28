import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib  # for saving the trained model
import matplotlib.pyplot as plt

# -----------------------------
# LOAD CLEAN LABELED CSV
# -----------------------------
csv_path = r"C:\Users\HP\Desktop\final\ipfp_features_all_patients_labeled_clean.csv"
df = pd.read_csv(csv_path)

print("First 5 rows of dataset:")
print(df.head())

# -----------------------------
# PREPARE FEATURES & LABELS
# -----------------------------
X = df[['Mean', 'Std', 'Contrast', 'Homogeneity']]
y = df['Label']

print("Unique labels in dataset:", y.unique())  # should be [0, 1]

# -----------------------------
# SPLIT TRAIN/TEST
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# TRAIN RANDOM FOREST
# -----------------------------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# -----------------------------
# SAVE TRAINED MODEL
# -----------------------------
joblib.dump(clf, "oa_rf_model.joblib")
print("\nTrained Random Forest model saved as oa_rf_model.joblib")

# -----------------------------
# PREDICTION
# -----------------------------
y_pred = clf.predict(X_test)

# -----------------------------
# EVALUATION
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nOA Detection Performance:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# FEATURE IMPORTANCE PLOT
# -----------------------------
features = ['Mean', 'Std', 'Contrast', 'Homogeneity']
importances = clf.feature_importances_

feat_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(6,4))
plt.bar(feat_df['Feature'], feat_df['Importance'], color='skyblue')
plt.title("Random Forest Feature Importance (IPFP features)")
plt.ylabel("Importance")
plt.xlabel("Feature")
plt.show()

print("Feature importances:")
print(feat_df)
