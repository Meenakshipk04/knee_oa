import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -----------------------------
# PATHS
# -----------------------------
DATA_PATH = r"C:\Users\HP\Desktop\final\MRNet-v1.0"
CSV_PATH = os.path.join(DATA_PATH, "train-abnormal.csv")

# -----------------------------
# DATASET CLASS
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
        volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-5)  # avoid div by 0

        mid = volume.shape[0] // 2
        slice_img = volume[mid]

        slice_img = torch.tensor(slice_img, dtype=torch.float32).unsqueeze(0)  # add channel dim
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
            nn.Linear(32 * 64 * 64, 64),  # assumes input slices are 256x256
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# -----------------------------
# TRAINING SETUP
# -----------------------------
dataset = MRNetDataset(
    CSV_PATH,
    os.path.join(DATA_PATH, "train", "sagittal")
)

loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = SimpleCNN()
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# TRAIN LOOP
# -----------------------------
EPOCHS = 3

for epoch in range(EPOCHS):
    running_loss = 0.0
    for images, labels in loader:
        outputs = model(images).squeeze()
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(loader):.4f}")

print("Training completed.")
# Save the trained model
torch.save(model.state_dict(), "simple_cnn.pth")
print("Model saved as simple_cnn.pth")
