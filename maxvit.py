# =========================================================
# Facial Expression Recognition
# MaxViT-T + Mixup + Label Smoothing + Warmup LR
# FIXED: GeM explosion, correct backbone usage
# UPDATED: Early Stopping now tracks Macro F1-Score
# =========================================================

import os, random, warnings
import numpy as np
import pandas as pd
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

warnings.filterwarnings("ignore")

# ─── PATHS & CONFIG ───────────────────────────────────────
TRAIN_DIR = "data/Training_data"
TEST_DIR  = "data/test/test"
REF_CSV   = "data/reference.csv"

MODEL_SAVE_PATH = "fer_maxvit_fixed.pth"
SUBMISSION_PATH = "submission_maxvit_fixed.csv"

SEED          = 42
IMG_SIZE      = 224
BATCH_SIZE    = 16
EPOCHS        = 50
WARMUP_EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY  = 1e-4
TTA_STEPS     = 7
MIXUP_ALPHA   = 0.3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise"]
NUM_CLASSES = len(CLASS_NAMES)  # = 6, always derived from list

# ─── SEED ─────────────────────────────────────────────────
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# ─── FACE DETECTOR ────────────────────────────────────────
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def detect_bbox(pil_img):
    img  = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(48, 48)
    )
    return faces[0] if len(faces) > 0 else None

# ─── PRE-CACHE DETECTIONS ─────────────────────────────────
print("⏳ Pre-caching face detections …")
face_cache  = {}
image_paths = []
labels      = []

for idx, cls in enumerate(CLASS_NAMES):
    class_dir = os.path.join(TRAIN_DIR, cls)
    if not os.path.exists(class_dir):
        print(f"  ⚠️  Missing folder: {cls}")
        continue
    for f in os.listdir(class_dir):
        if f.lower().endswith((".jpg", ".png")):
            p = os.path.join(class_dir, f)
            image_paths.append(p)
            labels.append(idx)

for p in image_paths:
    img = Image.open(p).convert("RGB")
    face_cache[p] = detect_bbox(img)

found = sum(v is not None for v in face_cache.values())
print(f"✅ Cached {len(face_cache)} images | faces found: {found}")

# ─── TRANSFORMS ───────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomApply([transforms.ColorJitter(0.3, 0.3, 0.2, 0.05)], p=0.7),
    transforms.RandomGrayscale(p=0.1),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.1)),
])

valid_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

tta_transforms = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ─── DATASET ──────────────────────────────────────────────
class FERDataset(Dataset):
    def __init__(self, paths, labels, transform, cache):
        self.paths     = paths
        self.labels    = labels
        self.transform = transform
        self.cache     = cache

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p   = self.paths[idx]
        img = Image.open(p).convert("RGB")
        bbox = self.cache.get(p)
        if bbox is not None:
            x, y, w, h = bbox
            img = img.crop((x, y, x + w, y + h))
        return self.transform(img), self.labels[idx]

# ─── SPLIT & LOADERS ──────────────────────────────────────
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths, labels, test_size=0.15, stratify=labels, random_state=SEED
)

train_loader = DataLoader(
    FERDataset(train_paths, train_labels, train_transforms, face_cache),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
)
val_loader = DataLoader(
    FERDataset(val_paths, val_labels, valid_transforms, face_cache),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
)

# ─── MODEL ────────────────────────────────────────────────
# KEY FIX: never manually call backbone.stem / backbone.blocks.
# MaxViT's internal blocks mix CNN (4D) and ViT (3D) tensors.
# Touching them externally breaks the shapes and causes GeM to explode.
# Instead: load the full backbone, inspect its real output size,
# then replace ONLY the final Linear with our custom head.

class MaxViT_FER(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = models.maxvit_t(
            weights=models.MaxVit_T_Weights.IMAGENET1K_V1
        )

        # MaxViT classifier is: [AdaptiveAvgPool2d, Flatten, LayerNorm, Linear]
        # We keep everything except the last Linear (which outputs 1000 classes).
        # backbone(x) now outputs a flat [B, 512] vector — safe for our head.
        in_features = self.backbone.classifier[-1].in_features  # 512
        self.backbone.classifier[-1] = nn.Identity()            # remove 1000-class head

        # Staggered dropout head
        self.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.backbone(x)   # → [B, 512], backbone handles pooling internally
        return self.head(x)    # → [B, num_classes]

model = MaxViT_FER().to(DEVICE)

# Quick shape check — catches any future shape bug immediately
with torch.no_grad():
    _dummy = torch.randn(2, 3, 224, 224).to(DEVICE)
    _out   = model(_dummy)
    assert _out.shape == (2, NUM_CLASSES), \
        f"Unexpected output shape: {_out.shape}"
    del _dummy, _out
print(f"✅ Model output shape verified: [B, {NUM_CLASSES}]")

# ─── LOSS WITH SAFE WEIGHTS ───────────────────────────────
counts  = np.bincount(train_labels, minlength=NUM_CLASSES).astype(float)
weights = counts.sum() / (counts + 1e-6)
weights = weights / weights.mean()
weights = np.clip(weights, 0.1, 10.0)          # prevent inf if a class is missing
weights = torch.tensor(weights, dtype=torch.float).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

# ─── MIXUP ────────────────────────────────────────────────
def mixup_batch(x, y, alpha=MIXUP_ALPHA):
    lam   = np.random.beta(alpha, alpha)
    idx   = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam

def mixup_criterion(pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ─── OPTIMIZER + WARMUP SCHEDULER ────────────────────────
optimizer = optim.AdamW(model.parameters(),
                        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    progress = (epoch - WARMUP_EPOCHS) / max(EPOCHS - WARMUP_EPOCHS, 1)
    return 0.5 * (1.0 + np.cos(np.pi * progress))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler    = GradScaler()

# ─── EARLY STOPPING (UPDATED FOR F1-SCORE) ────────────────
class EarlyStopping:
    def __init__(self, patience=8, mode='max'):
        self.patience   = patience
        self.mode       = mode
        self.best_score = -np.inf if mode == 'max' else np.inf
        self.counter    = 0
        self.best_state = None

    def step(self, score, model):
        is_better = score > self.best_score + 1e-4 if self.mode == 'max' else score < self.best_score - 1e-4

        if is_better:
            self.best_score = score
            self.counter    = 0
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
            return False

        self.counter += 1
        return self.counter >= self.patience

# ─── TRAIN / VALID ────────────────────────────────────────
def train_epoch(model, loader):
    model.train()
    total_loss, preds, gts = 0.0, [], []

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        use_mixup = random.random() < 0.7
        if use_mixup:
            x, y_a, y_b, lam = mixup_batch(x, y)

        optimizer.zero_grad()
        with autocast():
            out  = model(x)
            loss = mixup_criterion(out, y_a, y_b, lam) if use_mixup \
                   else criterion(out, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        preds.extend(out.argmax(1).cpu().numpy())
        gts.extend(y.cpu().numpy())

    return total_loss / len(loader), accuracy_score(gts, preds)


def valid_epoch(model, loader):
    model.eval()
    total_loss, preds, gts = 0.0, [], []

    with torch.no_grad(), autocast():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out  = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()
            preds.extend(out.argmax(1).cpu().numpy())
            gts.extend(y.cpu().numpy())

    return total_loss / len(loader), accuracy_score(gts, preds), gts, preds

# ─── TRAINING LOOP ────────────────────────────────────────
# Default mode='max' tracks the highest score
early_stopper = EarlyStopping(patience=8, mode='max')

for epoch in range(EPOCHS):
    current_lr = optimizer.param_groups[0]['lr']
    print(f"\nEpoch {epoch+1}/{EPOCHS}  |  LR: {current_lr:.2e}")

    tr_loss, tr_acc               = train_epoch(model, train_loader)
    va_loss, va_acc, va_gt, va_pr = valid_epoch(model, val_loader)

    # Calculate Macro F1
    va_macro_f1 = f1_score(va_gt, va_pr, average='macro')

    scheduler.step()

    is_best = va_macro_f1 > early_stopper.best_score

    print(f"Train  Loss: {tr_loss:.4f} | Acc: {tr_acc:.4f}")
    print(f"Val    Loss: {va_loss:.4f} | Acc: {va_acc:.4f} | F1: {va_macro_f1:.4f}  {'★ best F1' if is_best else ''}")

    print(classification_report(
        va_gt, va_pr,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        digits=4, zero_division=0
    ))

    # Pass the Macro F1 score to the early stopper instead of loss
    if early_stopper.step(va_macro_f1, model):
        print("⏹ Early stopping — restoring best weights")
        model.load_state_dict(early_stopper.best_state)
        break

# Guarantee we load the best state before saving/inferring,
# even if early stopping wasn't triggered
if early_stopper.best_state is not None:
    model.load_state_dict(early_stopper.best_state)

torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"\n✅ Model saved → {MODEL_SAVE_PATH}")

# ─── CONFUSION MATRIX ─────────────────────────────────────
# Running a quick validation pass on the restored best weights to get the final CM
_, _, final_gt, final_pr = valid_epoch(model, val_loader)
cm = confusion_matrix(final_gt, final_pr, labels=list(range(NUM_CLASSES)))
print("\n🧩 Best Model Confusion Matrix:\n", cm)

# ─── SUBMISSION ───────────────────────────────────────────
print("\n📝 Generating submission …")
model.eval()

ref_df         = pd.read_csv(REF_CSV)
test_ids       = ref_df["ID"].astype(str).tolist()
predictions    = []
FALLBACK_CLASS = CLASS_NAMES[int(np.argmax(counts))]

for img_id in test_ids:
    img_path = os.path.join(TEST_DIR, img_id.strip() + ".jpg")
    if not os.path.exists(img_path):
        predictions.append(FALLBACK_CLASS)
        continue

    image = Image.open(img_path).convert("RGB")
    bbox  = detect_bbox(image)
    if bbox is not None:
        x, y, w, h = bbox
        image = image.crop((x, y, x + w, y + h))

    prob_sum = np.zeros(NUM_CLASSES)

    # 1 clean pass
    img_clean = valid_transforms(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), autocast():
        prob_sum += torch.softmax(model(img_clean), 1).cpu().numpy()[0]

    # TTA passes
    for _ in range(TTA_STEPS - 1):
        img_tta = tta_transforms(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad(), autocast():
            prob_sum += torch.softmax(model(img_tta), 1).cpu().numpy()[0]

    predictions.append(CLASS_NAMES[np.argmax(prob_sum / TTA_STEPS)])

submission = pd.DataFrame({"ID": test_ids, "Label": predictions})
submission.to_csv(SUBMISSION_PATH, index=False)
print(f"✅ Submission saved → {SUBMISSION_PATH}")
