import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


BASE_PATH = '.'
REFERENCE_CSV = 'data/reference.csv'
TRAIN_DIR = "data/Training_data"
TEST_DIR = "data/test/test"

MODEL_NAME = "transformer"
SUBMISSION_PATH = os.path.join(BASE_PATH, f'{MODEL_NAME}_submission.csv')

# Decreasing Runtime
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# Config
IMG_SIZE = 48
PATCH_SIZE = 8
EMBED_DIM = 256
NUM_HEADS = 8
DEPTH = 6
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3


class EmotionDataset(Dataset):
    def __init__(self, file_paths, labels=None, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]

        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        if self.labels is not None:
            return image, torch.tensor(self.labels[idx], dtype=torch.long)
        return image


# Normalization
normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])


# Augmentation
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    normalize,
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    normalize
])


class_names = sorted(os.listdir(TRAIN_DIR))
class_to_idx = {cls_name: i for i, cls_name in enumerate(class_names)}
idx_to_class = {i: cls_name for cls_name, i in class_to_idx.items()}

all_paths, all_labels = [], []

for cls_name in class_names:
    cls_dir = os.path.join(TRAIN_DIR, cls_name)
    if os.path.isdir(cls_dir):
        for file in os.listdir(cls_dir):
            all_paths.append(os.path.join(cls_dir, file))
            all_labels.append(class_to_idx[cls_name])

# Train Test split
X_train, X_val, y_train, y_val = train_test_split(all_paths, all_labels, test_size=0.20, stratify=all_labels, random_state=42)

train_dataset = EmotionDataset(X_train, y_train, transform=train_transform)
val_dataset = EmotionDataset(X_val, y_val, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE*2, shuffle=False, num_workers=4, pin_memory=True)

print(f"Training: {len(X_train)}")
print(f"Validation: {len(X_val)}")


class PatchEmbedding(nn.Module):
    def __init__(self, patch_size=8, in_chans=1, embed_dim=256):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)

class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
    def forward(self, x):
        attn_output, _ = self.multihead_attn(x, x, x)
        return attn_output

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.l1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.l2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(0.1)
    def forward(self, x):
        return self.drop(self.l2(self.act(self.l1(x))))

class SingleBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = Attention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio))
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class Transformer(nn.Module):
    def __init__(self, img_size=48, patch_size=8, in_chans=1, num_classes=6, embed_dim=256, depth=6, num_heads=8):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = (img_size // patch_size) ** 2

        self.classification_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.position_drop = nn.Dropout(p=0.1)

        self.blocks = nn.ModuleList([SingleBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(embed_dim, num_classes))

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        classification_tokens = self.classification_token.expand(B, -1, -1)
        x = torch.cat((classification_tokens, x), dim=1)
        x = x + self.position_embed
        x = self.position_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return self.head(x[:, 0])

model = Transformer(
    img_size=IMG_SIZE,
    patch_size=PATCH_SIZE,
    in_chans=1,
    num_classes=len(class_names),
    embed_dim=EMBED_DIM,
    depth=DEPTH,
    num_heads=NUM_HEADS
).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scaler = torch.cuda.amp.GradScaler()

best_val_acc = 0.0
best_weights_path = f"{BASE_PATH}/{MODEL_NAME}_best.pth"

if __name__ == '__main__':
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            with torch.autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                with torch.autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)

        val_acc = (np.array(all_preds) == np.array(all_targets)).mean()
        macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        weighted_f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)

        print(f"Epoch [{epoch+1}/{EPOCHS}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_weights_path)
            print(f"Weights Saved")

    print(f"Training Done")


    # Inference Part
    ref_df = pd.read_csv(REFERENCE_CSV)
    original_ids = ref_df['ID'].astype(str).tolist()
    test_paths = [os.path.join(TEST_DIR, f"{img_id.strip()}.jpg" if not img_id.endswith('.jpg') else img_id.strip()) for img_id in original_ids]

    test_dataset = EmotionDataset(test_paths, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE*2, shuffle=False, num_workers=4, pin_memory=True)


    def create_final_submission(weights_path, output_csv_path):
        if not test_loader: return

        model.load_state_dict(torch.load(weights_path))
        model.eval()
        predictions = []

        with torch.no_grad():
            for images in test_loader:
                images = images.to(DEVICE)
                with torch.autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu"):
                    p1 = torch.softmax(model(images), dim=1)
                    p2 = torch.softmax(model(torch.flip(images, dims=[3])), dim=1)

                    crop_size = int(IMG_SIZE * 0.90)
                    zoomed = TF.resize(TF.center_crop(images, [crop_size, crop_size]), [IMG_SIZE, IMG_SIZE], antialias=True)
                    p3 = torch.softmax(model(zoomed), dim=1)

                    p4 = torch.softmax(model(torch.flip(zoomed, dims=[3])), dim=1)

                    bright = TF.adjust_brightness(images, 1.2)
                    p5 = torch.softmax(model(bright), dim=1)

                    avg_probs = (p1 + p2 + p3 + p4 + p5) / 5.0
                    preds = torch.argmax(avg_probs, dim=1)

                predictions.extend(preds.cpu().numpy())

        pd.DataFrame({"ID": original_ids, "Label": [idx_to_class[p] for p in predictions]}).to_csv(output_csv_path, index=False)
        print(f"Saved Final Submission {output_csv_path}")

    if os.path.exists(best_weights_path):
        create_final_submission(best_weights_path, SUBMISSION_PATH)
