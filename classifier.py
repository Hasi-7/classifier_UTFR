import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
# from sklearn.model_selection import train_test_split
from PIL import Image
import os

# CONFIGURATIONS
CLASS_MAP = {
    "blue cone": 0,
    "no cone": 1,
    "small orange cone": 2,
    "large orange cone": 3,
    "yellow cone": 4
}

EPOCHS = 300

class ConeDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.paths = []
        self.labels = []
        self.transform = transform

        for cname, label in CLASS_MAP.items():
            class_dir = os.path.join(root_dir, cname.replace(" ", "_"))

            if not os.path.isdir(class_dir):
                print(f"[WARN] Missing folder: {class_dir}")
                continue

            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".png")):
                    self.paths.append(os.path.join(class_dir, fname))
                    self.labels.append(label)

        print(f"[INFO] Loaded {len(self.paths)} images.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)

        return img, label


# DEVICE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# DATASET
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
    transforms.RandomResizedCrop(128, scale=(0.8, 1.0)),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

TRAIN_DIR = "crops/train"
VAL_DIR   = "crops/valid"
TEST_DIR  = "crops/test"


# train, validation, tets split
train_dataset = ConeDataset(TRAIN_DIR, transform=train_transform)
val_dataset   = ConeDataset(VAL_DIR,   transform=test_transform)
test_dataset  = ConeDataset(TEST_DIR,  transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size = 64, shuffle = True)
val_loader = DataLoader(val_dataset, batch_size = 64, shuffle = False)
test_loader = DataLoader(test_dataset, batch_size = 64, shuffle = False)

# CNN MODEL
class cnn(nn.Module):
    def __init__(self, num_class=5):  
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.adapt = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_class),
        )

    def forward(self, x):
        x = self.layers(x)
        x = self.adapt(x)
        x = self.classifier(x)
        return x
    
model = cnn().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

best_vloss = float('inf')

for epoch in range(EPOCHS):

    # ===== TRAIN =====
    model.train()
    train_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * x.size(0)

    train_loss /= len(train_loader.dataset)


    # ===== VALIDATE =====
    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)

            out = model(x)
            loss = criterion(out, y)

            val_loss += loss.item() * x.size(0)

            _, preds = torch.max(out, 1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    val_loss /= len(val_loader.dataset)
    val_accuracy = correct / total


    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}")

    # ===== SAVE BEST MODEL =====
    if val_loss < best_vloss:
        best_vloss = val_loss
        torch.save(model.state_dict(), "best.pt")