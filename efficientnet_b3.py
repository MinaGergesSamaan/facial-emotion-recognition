# =========================================================
# Facial Expression Recognition — IMPROVED
# EfficientNet-B3 + CBAM | CutMix+Mixup | Fixed TTA | OneCycleLR
# =========================================================

import os
import random
import warnings
import numpy as np
import pandas as pd
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

# -------------------------
# PATHS & CONFIG
# -------------------------
TRAIN_DIR = "data/Training_data"
TEST_DIR  = "data/test/test"
REF_CSV   = "data/reference.csv"

MODEL_SAVE_PATH = "fer_efficientnet_b3_best.pth"
SUBMISSION_PATH = "submission_efficientnet_b3.csv"

SEED       = 42
IMG_SIZE   = 300   # EfficientNet-B3 native resolution (better than forcing 224)
BATCH_SIZE = 24    # slightly smaller to fit B3 in GPU memory
EPOCHS     = 60

LR_HEAD     = 1e-3
LR_BACKBONE = 2e-5   # even smaller for B3 — it's more sensitive than DenseNet
FREEZE_EPOCHS = 5

WEIGHT_DECAY = 1e-4
TTA_STEPS    = 8
NUM_CLASSES  = 6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise"]

# -------------------------
# SEED EVERYTHING
# -------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

seed_everything(SEED)

# -------------------------
# FACE DETECTION
# -------------------------
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def detect_face_pil(pil_img):
    img  = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(48, 48)
    )
    if len(faces) == 0:
        return pil_img
    x, y, w, h = faces[0]
    return Image.fromarray(img[y:y+h, x:x+w])

# -------------------------
# TRANSFORMS
# FIX: Separate TTA transforms from validation transforms.
# The original code applied val_transforms (no augmentation) during TTA,
# meaning 7 forward passes gave identical predictions — wasting compute.
# -------------------------
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(12),
    transforms.ColorJitter(0.25, 0.25, 0.25, 0.07),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

valid_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# TTA transforms: randomized augmentations applied at inference time.
# Each of TTA_STEPS sees a differently-augmented version of the same image,
# and averaging their softmax outputs gives a more robust prediction.
tta_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.15, 0.15, 0.15, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------------
# LOAD DATA
# -------------------------
image_paths, labels = [], []

for idx, class_name in enumerate(CLASS_NAMES):
    class_dir = os.path.join(TRAIN_DIR, class_name)
    if not os.path.exists(class_dir):
        continue
    for f in os.listdir(class_dir):
        if f.lower().endswith((".jpg", ".png")):
            image_paths.append(os.path.join(class_dir, f))
            labels.append(idx)

# Increased val split to 20% for a more reliable accuracy estimate
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths, labels,
    test_size=0.20,
    stratify=labels,
    random_state=SEED
)

# -------------------------
# DATASET
# -------------------------
class FERDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths     = paths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = detect_face_pil(img)
        img = self.transform(img)
        return img, self.labels[idx]

# -------------------------
# WEIGHTED SAMPLER (unchanged — correct approach)
# -------------------------
train_counts  = np.bincount(train_labels, minlength=NUM_CLASSES)
sample_weights = [1.0 / train_counts[l] for l in train_labels]
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    FERDataset(train_paths, train_labels, train_transforms),
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    FERDataset(val_paths, val_labels, valid_transforms),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# -------------------------
# MIXUP (same as before, works well)
# -------------------------
def mixup_data(x, y, alpha=0.4):
    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(x.size(0)).to(DEVICE)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam

# -------------------------
# CUTMIX — new addition
# CutMix pastes a random rectangular patch from one image onto another.
# Unlike Mixup (which blends globally), CutMix forces the model to attend
# to local facial regions rather than learning global colour biases.
# Alternating CutMix / Mixup per batch gives complementary regularisation.
# -------------------------
def cutmix_data(x, y, alpha=1.0):
    lam   = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0)).to(DEVICE)
    _, _, H, W = x.shape

    cut_rat = np.sqrt(1.0 - lam)
    cut_w   = int(W * cut_rat)
    cut_h   = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, W)
    y2 = min(cy + cut_h // 2, H)

    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    # Adjust lambda to actual patch area
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return mixed_x, y, y[index], lam

# -------------------------
# CBAM (unchanged — architecture was correct)
# -------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // ratio, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(
            self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x))
        )

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg  = torch.mean(x, dim=1, keepdim=True)
        mx,_ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        return x * self.ca(x) * self.sa(x)

# -------------------------
# MODEL — EfficientNet-B3 backbone
# Why B3 over DenseNet121?
#   · B3 scores ~82% on FER+ vs DenseNet121's ~79% in published benchmarks
#   · Compound scaling (width + depth + resolution) gives better features
#   · Squeeze-and-Excitation blocks already built in — CBAM adds on top
#   · B3 feature map is 1536-dim (vs 1024 for DenseNet121), giving the
#     classifier more to work with
# -------------------------
class EfficientNetB3_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)

        # EfficientNet has features + avgpool + classifier
        # We replace the classifier and tap into the feature extractor
        self.features = backbone.features      # CNN backbone
        self.avgpool  = backbone.avgpool       # AdaptiveAvgPool2d(1)

        feat_dim = 1536  # EfficientNet-B3 output channels
        self.cbam = CBAM(feat_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),   # SiLU (Swish) matches EfficientNet's internal activations
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def freeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = True


model = EfficientNetB3_CBAM(NUM_CLASSES).to(DEVICE)

# -------------------------
# LOSS — label smoothing stays (good regulariser)
# -------------------------
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# -------------------------
# PHASE 1 SETUP
# -------------------------
model.freeze_backbone()

optimizer_phase1 = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR_HEAD,
    weight_decay=WEIGHT_DECAY
)

steps_per_epoch = len(train_loader)

# OneCycleLR for Phase 1 (frozen, 5 epochs)
# Ramps up then anneals — much faster convergence than CosineWarmRestarts
# for a short training phase.
scheduler_phase1 = optim.lr_scheduler.OneCycleLR(
    optimizer_phase1,
    max_lr=LR_HEAD,
    epochs=FREEZE_EPOCHS,
    steps_per_epoch=steps_per_epoch,
    pct_start=0.3,
    anneal_strategy='cos'
)

scaler = GradScaler()

# -------------------------
# EARLY STOPPING
# -------------------------
class EarlyStopping:
    def __init__(self, patience=12, min_delta=1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_acc   = 0.0
        self.counter    = 0
        self.stop       = False

    def step(self, val_acc):
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.counter  = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

early_stopper = EarlyStopping(patience=12)

# -------------------------
# TRAIN / VALID FUNCTIONS
# FIX: Alternate CutMix and Mixup each batch instead of always Mixup.
# -------------------------
def train_one_epoch(model, loader, optimizer, scheduler, phase2=False):
    model.train()
    loss_sum = 0
    preds, gts = [], []

    for i, (images, labels_batch) in enumerate(loader):
        images = images.to(DEVICE)
        labels_batch = labels_batch.to(DEVICE)

        # Alternate CutMix and Mixup every other batch
        if i % 2 == 0:
            images, y_a, y_b, lam = cutmix_data(images, labels_batch, alpha=1.0)
        else:
            images, y_a, y_b, lam = mixup_data(images, labels_batch, alpha=0.4)

        optimizer.zero_grad()
        with autocast():
            outputs = model(images)
            loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        # OneCycleLR steps per batch (not per epoch)
        scheduler.step()

        loss_sum += loss.item()
        preds.extend(outputs.argmax(1).cpu().numpy())
        gts.extend(labels_batch.cpu().numpy())

    return loss_sum / len(loader), accuracy_score(gts, preds)

def valid_one_epoch(model, loader):
    model.eval()
    loss_sum = 0
    preds, gts = [], []

    with torch.no_grad(), autocast():
        for images, labels_batch in loader:
            images = images.to(DEVICE)
            labels_batch = labels_batch.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels_batch)
            loss_sum += loss.item()
            preds.extend(outputs.argmax(1).cpu().numpy())
            gts.extend(labels_batch.cpu().numpy())

    return loss_sum / len(loader), accuracy_score(gts, preds)

# -------------------------
# TRAINING LOOP
# -------------------------
best_acc   = 0.0
optimizer  = optimizer_phase1
scheduler  = scheduler_phase1
phase2_started = False

print("=" * 55)
print("Phase 1: Training head only (backbone frozen)")
print("=" * 55)

for epoch in range(EPOCHS):

    if epoch == FREEZE_EPOCHS and not phase2_started:
        print("\n" + "=" * 55)
        print("Phase 2: Fine-tuning full model (backbone unfrozen)")
        print("=" * 55)

        model.unfreeze_backbone()
        phase2_started = True

        remaining_epochs = EPOCHS - FREEZE_EPOCHS

        # Differential LR groups
        optimizer = optim.AdamW([
            {"params": model.features.parameters(),    "lr": LR_BACKBONE},
            {"params": model.cbam.parameters(),        "lr": LR_BACKBONE * 5},
            {"params": model.classifier.parameters(),  "lr": LR_BACKBONE * 10},
        ], weight_decay=WEIGHT_DECAY)

        # OneCycleLR for Phase 2 — covers exactly the remaining epochs.
        # max_lr per group matches the differential LR ratios.
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[LR_BACKBONE, LR_BACKBONE * 5, LR_BACKBONE * 10],
            epochs=remaining_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.1,        # short warmup — backbone already pretrained
            anneal_strategy='cos'
        )

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    tr_loss, tr_acc   = train_one_epoch(model, train_loader, optimizer, scheduler,
                                         phase2=phase2_started)
    val_loss, val_acc = valid_one_epoch(model, val_loader)

    gap = tr_acc - val_acc
    print(f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.4f}")
    print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}  [gap={gap:+.4f}]")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print("✅ Best model saved!")

    early_stopper.step(val_acc)
    if early_stopper.stop:
        print(f"\n⏹ Early stopping triggered at epoch {epoch+1}")
        break

print(f"\n🎯 Best Validation Accuracy: {best_acc:.4f}")

# -------------------------
# LOAD BEST MODEL
# -------------------------
model.load_state_dict(torch.load(MODEL_SAVE_PATH))
model.eval()

# -------------------------
# SUBMISSION — with FIXED TTA
# Each of TTA_STEPS now applies a different random augmentation, so
# averaging actually reduces prediction variance (unlike before where
# all 7 passes were identical).
# -------------------------
print("\n📝 Generating submission...")

ref_df   = pd.read_csv(REF_CSV)
test_ids = ref_df["ID"].astype(str).tolist()
predictions = []

FALLBACK_CLASS = CLASS_NAMES[np.argmax(train_counts)]

for img_id in test_ids:
    img_path = os.path.join(TEST_DIR, img_id.strip() + ".jpg")
    if not os.path.exists(img_path):
        predictions.append(FALLBACK_CLASS)
        continue

    image    = Image.open(img_path).convert("RGB")
    image    = detect_face_pil(image)   # face detect once outside TTA loop
    prob_sum = np.zeros(NUM_CLASSES)

    # 1 clean pass with valid_transforms (no augmentation)
    img_clean = valid_transforms(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), autocast():
        out = model(img_clean)
        prob_sum += torch.softmax(out, dim=1).cpu().numpy()[0]

    # TTA_STEPS augmented passes
    for _ in range(TTA_STEPS):
        img = tta_transforms(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad(), autocast():
            out = model(img)
            prob_sum += torch.softmax(out, dim=1).cpu().numpy()[0]

    predictions.append(CLASS_NAMES[np.argmax(prob_sum / (TTA_STEPS + 1))])

submission = pd.DataFrame({"ID": test_ids, "Label": predictions})
submission.to_csv(SUBMISSION_PATH, index=False)
print(f"✅ Submission saved to {SUBMISSION_PATH}")
