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
import timm
from collections import Counter
import copy
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR


MODEL_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"

BASE_PATH = '.'
REFERENCE_CSV = 'data/reference.csv'
TRAIN_DIR = "data/Training_data"
TEST_DIR = "data/test/test"
SUBMISSION_PATH = os.path.join(BASE_PATH, f'{MODEL_NAME}_pseudo_labels.csv')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224
BATCH_SIZE = 16
ACCUM_STEPS = 10
EPOCHS = 15

MAX_LR = 2e-4
WEIGHT_DECAY = 0.05

drop_path_rate = 0.20
drop_rate = 0.30

EMA_DECAY = 0.997
GRADIENT_CLIPPING = 1.0

MIXUP_PROB = 0.35
MIXUP_ALPHA = 0.2



class EmotionDataset(Dataset):
    def __init__(self, file_paths, labels=None, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (IMG_SIZE, IMG_SIZE), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        if self.labels is not None:
            return image, torch.tensor(self.labels[idx], dtype=torch.long)
        return image, img_path

normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.90, 1.10)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.15),
    transforms.ColorJitter(brightness=0.15, contrast=0.20),
    transforms.ToTensor(),
    normalize
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    normalize
])

class_names = sorted(os.listdir(TRAIN_DIR))
class_to_idx = {cls_name: i for i, cls_name in enumerate(class_names)}
idx_to_class = {i: cls_name for cls_name, i in class_to_idx.items()}

all_paths, all_labels = [], []

# Load Original Data
for cls_name in class_names:
    cls_dir = os.path.join(TRAIN_DIR, cls_name)
    for file in os.listdir(cls_dir):
        all_paths.append(os.path.join(cls_dir, file))
        all_labels.append(class_to_idx[cls_name])

print(f"{len(all_paths)} original Training Images")


# Try to load Pseduo Data
try:
    pseudo_df = pd.read_csv("pseudo_labels.csv")
    for index, row in pseudo_df.iterrows():
        img_id = str(row['ID'])
        file_name = f"{img_id.strip()}.jpg" if not img_id.endswith('.jpg') else img_id.strip()
        full_path = os.path.join(TEST_DIR, file_name)

        label_name = row['Label']
        label_idx = class_to_idx[label_name]

        all_paths.append(full_path)
        all_labels.append(label_idx)

    print(f"Adding {len(pseudo_df)} Pseudo-Labels to the original data")

except FileNotFoundError:
    print("Running on train data only")


train_dataset = EmotionDataset(all_paths, all_labels, transform=train_transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)

# Attention Mechanism
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.l1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.l2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.l2(self.relu1(self.l1(self.avg_pool(x))))
        max_out = self.l2(self.relu1(self.l1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        return out * self.sa(out)

class ConvNeXtWithAttention(nn.Module):
    def __init__(self, model_name='convnextv2_tiny', num_classes=len(class_names), drop_rate=0.2, drop_path_rate=0.1):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, features_only=True, out_indices=(3,), drop_path_rate=drop_path_rate, drop_rate=drop_rate)
        in_features = self.backbone.feature_info[-1]['num_chs']
        self.cbam = CBAM(in_planes=in_features, ratio=16, kernel_size=7)
        self.head = nn.Sequential(nn.Dropout(drop_rate), nn.Linear(in_features, num_classes))

    def forward(self, x):
        features = self.backbone(x)[0]
        attended_features = self.cbam(features)
        pooled = attended_features.mean(dim=(2, 3))
        return self.head(pooled)


model = ConvNeXtWithAttention(model_name=MODEL_NAME, num_classes=len(class_names), drop_rate=drop_rate, drop_path_rate=drop_path_rate).to(DEVICE)
optimizer = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)

TOTAL_OPTIM_STEPS = EPOCHS * ((len(train_loader) + ACCUM_STEPS - 1) // ACCUM_STEPS)
WARMUP_EPOCHS = 2
WARMUP_STEPS = WARMUP_EPOCHS * ((len(train_loader) + ACCUM_STEPS - 1) // ACCUM_STEPS)

warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_STEPS)
cosine_scheduler = CosineAnnealingLR(optimizer, T_max=(TOTAL_OPTIM_STEPS - WARMUP_STEPS), eta_min=1e-6)
scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_STEPS])

class_counts = Counter(all_labels)
total_samples = sum(class_counts.values())
weights = [total_samples / (len(class_names) * class_counts[i]) for i in range(len(class_names))]
class_weights = torch.tensor(weights, dtype=torch.float).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

def mixup(images, labels, alpha=MIXUP_ALPHA):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(images.size(0), device=images.device)
    return lam * images + (1 - lam) * images[idx], labels, labels[idx], lam

class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.model.parameters(): p.requires_grad = False
    def update(self, model):
        with torch.no_grad():
            for ema_p, model_p in zip(self.model.parameters(), model.parameters()):
                ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1 - self.decay)
ema = EMA(model)


scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
os.makedirs(BASE_PATH, exist_ok=True)

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    optimizer.zero_grad()

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        with torch.autocast(device_type="cuda"):
            if np.random.rand() < MIXUP_PROB:
                images, y1, y2, lam = mixup(images, labels, alpha=MIXUP_ALPHA)
                outputs = model(images)
                loss = lam * criterion(outputs, y1) + (1 - lam) * criterion(outputs, y2)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
            loss = loss / ACCUM_STEPS

        scaler.scale(loss).backward()
        if (batch_idx + 1) % ACCUM_STEPS == 0 or (batch_idx + 1) == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIPPING)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scale <= scaler.get_scale(): scheduler.step()
            optimizer.zero_grad()
            ema.update(model)

        train_loss += loss.item() * ACCUM_STEPS

    avg_train_loss = train_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f}")


final_weights_path = f"{BASE_PATH}/{MODEL_NAME}.pth"
torch.save(ema.model.state_dict(), final_weights_path)
print(f"Saved Final Weights {final_weights_path}")


# Create Submission file
ref_df = pd.read_csv(REFERENCE_CSV)
original_ids = ref_df['ID'].astype(str).tolist()
test_paths = [os.path.join(TEST_DIR, f"{img_id.strip()}.jpg" if not img_id.endswith('.jpg') else img_id.strip()) for img_id in original_ids]

test_dataset = EmotionDataset(test_paths, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

def create_final_submission(weights_path, output_csv_path):
    model.load_state_dict(torch.load(weights_path))
    model.eval()
    predictions = []

    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(DEVICE)

            out1 = model(images)
            out2 = model(torch.flip(images, dims=[3]))

            crop_size = int(IMG_SIZE * 0.95)
            zoomed_images = TF.resize(TF.center_crop(images, [crop_size, crop_size]), [IMG_SIZE, IMG_SIZE], antialias=True)
            out3 = model(zoomed_images)
            out4 = model(torch.flip(zoomed_images, dims=[3]))

            p1, p2 = torch.softmax(out1, dim=1), torch.softmax(out2, dim=1)
            p3, p4 = torch.softmax(out3, dim=1), torch.softmax(out4, dim=1)

            avg_probs = (p1 + p2 + p3 + p4) / 4.0
            preds = torch.argmax(avg_probs, dim=1)

            predictions.extend(preds.cpu().numpy())

    submission = pd.DataFrame({"ID": original_ids, "Label": [idx_to_class[p] for p in predictions]})
    submission.to_csv(output_csv_path, index=False)
    print(f"saved submission to {output_csv_path}")


create_final_submission(final_weights_path, SUBMISSION_PATH)
