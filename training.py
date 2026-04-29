# training.py — Transfer Learning with ResNet18 (GPU optimized)
import os, cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

os.makedirs("models", exist_ok=True)
os.makedirs("assets", exist_ok=True)

# ── Device ────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

# ── Config ────────────────────────────────────────────────
DATASET_PATH = "dataset"
IMG_SIZE     = (224, 224)   # ResNet expects 224x224
EPOCHS       = 30
BATCH_SIZE   = 32
LR           = 0.0001       # lower LR for pretrained model
CLASS_NAMES  = ["alert", "drowsy"]

FOLDER_LABEL = {
    "Closed"  : 1,
    "Open"    : 0,
    "yawn"    : 1,
    "no_yawn" : 0,
}

# ── Dataset ───────────────────────────────────────────────
class DrowsinessDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X         = X
        self.y         = torch.tensor(y, dtype=torch.long)
        self.transform = transform

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        img = self.X[idx]
        if self.transform:
            img = self.transform(img)
        return img, self.y[idx]

def load_dataset():
    X, y = [], []
    for folder, label in FOLDER_LABEL.items():
        path  = os.path.join(DATASET_PATH, folder)
        if not os.path.exists(path):
            continue
        files = [f for f in os.listdir(path)
                 if f.lower().endswith(('.jpg','.png','.jpeg'))]
        print(f"[INFO] {folder}: {len(files)} images → {CLASS_NAMES[label]}")
        for fname in files:
            img = cv2.imread(os.path.join(path, fname))
            if img is None: continue
            img = cv2.resize(img, IMG_SIZE)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(img)
            y.append(label)
    return np.array(X, dtype=np.uint8), np.array(y, dtype=np.int64)

# ── ResNet18 Transfer Learning Model ──────────────────────
def build_model():
    # Load pretrained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last 2 blocks for fine-tuning
    for param in model.layer3.parameters():
        param.requires_grad = True
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Replace final classifier
    model.fc = nn.Sequential(
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 2)
    )
    return model.to(DEVICE)

# ── Plots ─────────────────────────────────────────────────
def plot_history(train_acc, val_acc, train_loss, val_loss):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(train_acc, label='Train', color='blue',   linewidth=2)
    ax1.plot(val_acc,   label='Val',   color='orange', linewidth=2)
    ax1.set_title('Accuracy vs Epoch', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])

    ax2.plot(train_loss, label='Train', color='blue',   linewidth=2)
    ax2.plot(val_loss,   label='Val',   color='orange', linewidth=2)
    ax2.set_title('Loss vs Epoch', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle('ResNet18 Training — Drowsiness Detection', fontsize=16)
    plt.tight_layout()
    plt.savefig("assets/training_graphs.png", dpi=150)
    plt.show()
    print("[INFO] ✅ Saved: assets/training_graphs.png")

def plot_confusion_matrix(y_true, y_pred):
    cm   = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("assets/confusion_matrix.png", dpi=150)
    plt.show()
    print("[INFO] ✅ Saved: assets/confusion_matrix.png")

# ── Main ──────────────────────────────────────────────────
def train():
    print("\n[STEP 1] Loading dataset...")
    X, y = load_dataset()
    print(f"[INFO] Total: {len(X)} images")

    # ImageNet normalization (required for ResNet)
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    print("\n[STEP 2] Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42
    )
    print(f"[INFO] Train:{len(X_train)} | Val:{len(X_val)} | Test:{len(X_test)}")

    train_loader = DataLoader(DrowsinessDataset(X_train, y_train, train_transform),
                              batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(DrowsinessDataset(X_val,   y_val,   test_transform),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(DrowsinessDataset(X_test,  y_test,  test_transform),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print("\n[STEP 3] Loading pretrained ResNet18...")
    model     = build_model()
    criterion = nn.CrossEntropyLoss()

    # Only optimize unfrozen parameters
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    patience_cnt = 0
    PATIENCE     = 8
    train_acc_h, val_acc_h     = [], []
    train_loss_h, val_loss_h   = [], []

    print(f"\n[STEP 4] Training ResNet18 on {DEVICE}...")
    for epoch in range(1, EPOCHS + 1):

        # Train
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            t_loss    += loss.item()
            t_correct += (out.argmax(1) == labels).sum().item()
            t_total   += labels.size(0)

        # Validate
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out      = model(imgs)
                v_loss  += criterion(out, labels).item()
                v_correct += (out.argmax(1) == labels).sum().item()
                v_total   += labels.size(0)

        t_acc = t_correct / t_total
        v_acc = v_correct / v_total
        t_l   = t_loss / len(train_loader)
        v_l   = v_loss / len(val_loader)

        train_acc_h.append(t_acc)
        val_acc_h.append(v_acc)
        train_loss_h.append(t_l)
        val_loss_h.append(v_l)
        scheduler.step()

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train: {t_acc*100:.2f}% loss:{t_l:.4f} | "
              f"Val: {v_acc*100:.2f}% loss:{v_l:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), "models/best_model.pth")
            print(f"  ✅ Best model saved! Val Acc: {v_acc*100:.2f}%")
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"[INFO] Early stopping at epoch {epoch}")
                break

    # Test
    print("\n[STEP 5] Final evaluation...")
    model.load_state_dict(torch.load("models/best_model.pth"))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs  = imgs.to(DEVICE)
            preds = model(imgs).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100
    print(f"\n{'='*50}")
    print(f"✅ Test Accuracy : {acc:.2f}%")
    print(f"Best Val Accuracy: {best_val_acc*100:.2f}%")
    print(f"{'='*50}")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

    plot_history(train_acc_h, val_acc_h, train_loss_h, val_loss_h)
    plot_confusion_matrix(all_labels, all_preds)

    torch.save(model.state_dict(), "models/drowsiness_resnet18.pth")
    print("✅ Saved → models/drowsiness_resnet18.pth")
    print("🎉 Training complete!")

if __name__ == "__main__":
    train()