import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ─── 1. Data Augmentation (training) vs simple transforms (val/test) ───
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Dataset path
    data_dir = r"c:\Users\dell\Downloads\Phone Link\dataset\deepfake_detector\data\train"

    if not os.path.exists(data_dir):
        print(f"Dataset directory not found at {data_dir}. Did you run preprocess.py?")
        return

    # ─── 2. Train / Validation / Test Split (70 / 15 / 15) ───
    full_dataset = datasets.ImageFolder(data_dir, transform=None)  # no transform yet
    class_names = full_dataset.classes
    total = len(full_dataset)
    print(f"Classes: {class_names}")
    print(f"Total images found: {total}")

    if total == 0:
        print("No images found! Aborting training.")
        return

    train_size = int(0.70 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size

    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"Split → Train: {train_size}, Val: {val_size}, Test: {test_size}")

    # Apply different transforms to each split via wrapper
    class TransformSubset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            img, label = self.subset[idx]
            if self.transform:
                img = self.transform(img)
            return img, label

    train_dataset = TransformSubset(train_set, train_transforms)
    val_dataset   = TransformSubset(val_set,   eval_transforms)
    test_dataset  = TransformSubset(test_set,  eval_transforms)

    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=0)

    # ─── 3. Model Setup ───
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # ─── 4. Training + Validation Loop ───
    num_epochs = 10
    best_val_acc = 0.0
    best_model_wts = None
    models_dir = r"c:\Users\dell\Downloads\Phone Link\dataset\deepfake_detector\models"
    os.makedirs(models_dir, exist_ok=True)

    print(f"\nStarting training for {num_epochs} epochs...")
    print("=" * 70)
    start_time = time.time()

    for epoch in range(num_epochs):
        # ── Training Phase ──
        model.train()
        train_loss = 0.0
        train_corrects = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            train_corrects += torch.sum(preds == labels.data)

        epoch_train_loss = train_loss / train_size
        epoch_train_acc  = train_corrects.double() / train_size

        # ── Validation Phase ──
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        all_val_preds = []
        all_val_labels = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                all_val_preds.extend(preds.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / val_size
        epoch_val_acc  = val_corrects.double() / val_size

        # ── Extended Metrics on Validation Set ──
        val_precision = precision_score(all_val_labels, all_val_preds, average='binary', zero_division=0)
        val_recall    = recall_score(all_val_labels, all_val_preds, average='binary', zero_division=0)
        val_f1        = f1_score(all_val_labels, all_val_preds, average='binary', zero_division=0)

        # ── Overfitting Check ──
        overfit_gap = epoch_train_acc.item() - epoch_val_acc.item()
        overfit_flag = " ⚠️ OVERFITTING" if overfit_gap > 0.10 else ""

        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train  → Loss: {epoch_train_loss:.4f}  Acc: {epoch_train_acc:.4f}")
        print(f"  Val    → Loss: {epoch_val_loss:.4f}  Acc: {epoch_val_acc:.4f}")
        print(f"  Val Metrics → Prec: {val_precision:.4f}  Recall: {val_recall:.4f}  F1: {val_f1:.4f}")
        print(f"  Train-Val Gap: {overfit_gap:.4f}{overfit_flag}")
        print("-" * 70)

        # Save best model based on validation accuracy
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_wts = model.state_dict().copy()

    time_elapsed = time.time() - start_time
    print(f"\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")

    # ─── 5. Save Best Model ───
    save_path = os.path.join(models_dir, "deepfake_resnet18.pth")
    if best_model_wts:
        torch.save(best_model_wts, save_path)
    else:
        torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

    # ─── 6. Final Evaluation on Test Set ───
    print("\n" + "=" * 70)
    print("FINAL EVALUATION ON HELD-OUT TEST SET")
    print("=" * 70)

    # Load best weights for test evaluation
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    test_corrects = 0
    all_test_preds = []
    all_test_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            test_corrects += torch.sum(preds == labels.data)
            all_test_preds.extend(preds.cpu().numpy())
            all_test_labels.extend(labels.cpu().numpy())

    test_acc = test_corrects.double() / test_size
    test_precision = precision_score(all_test_labels, all_test_preds, average='binary', zero_division=0)
    test_recall    = recall_score(all_test_labels, all_test_preds, average='binary', zero_division=0)
    test_f1        = f1_score(all_test_labels, all_test_preds, average='binary', zero_division=0)

    print(f"\nTest Accuracy:  {test_acc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall:    {test_recall:.4f}")
    print(f"Test F1 Score:  {test_f1:.4f}")

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(all_test_labels, all_test_preds)
    print(f"  {class_names}")
    for i, row in enumerate(cm):
        print(f"  {class_names[i]}: {row}")

    print(f"\nClassification Report:")
    print(classification_report(all_test_labels, all_test_preds, target_names=class_names))

if __name__ == '__main__':
    main()
