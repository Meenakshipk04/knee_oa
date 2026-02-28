import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------
# PATHS
# -----------------------------
DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"
CSV_PATH = os.path.join(DATA_PATH, "valid-abnormal.csv")
MODEL_PATH = r"C:\Users\HP\Desktop\final\simple_cnn.pth"

# -----------------------------
# DATASET
# -----------------------------
class MRNetDataset(Dataset):
    def __init__(self, csv_file, root_dir):
        self.labels = pd.read_csv(csv_file, header=None)
        self.root_dir = root_dir

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        file_id = int(self.labels.iloc[idx, 0])
        label = int(self.labels.iloc[idx, 1])

        file_name = f"{file_id:04d}.npy"
        volume = np.load(os.path.join(self.root_dir, file_name))

        volume = volume.astype("float32")
        volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-5)

        mid = volume.shape[0] // 2
        slice_img = volume[mid]

        slice_img = torch.tensor(slice_img, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.float32)

        return slice_img, label

# -----------------------------
# MODEL
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 64 * 64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# -----------------------------
# LOAD DATA & MODEL
# -----------------------------
dataset = MRNetDataset(
    CSV_PATH,
    os.path.join(DATA_PATH, "valid", "sagittal")
)

loader = DataLoader(dataset, batch_size=4, shuffle=False)

model = SimpleCNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# -----------------------------
# VALIDATION
# -----------------------------
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images).squeeze()
        preds = (outputs > 0.5).float()

        y_true.extend(labels.numpy())
        y_pred.extend(preds.numpy())

acc = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print(f"Validation Accuracy: {acc*100:.2f}%")
print("Confusion Matrix:")
print(cm)
