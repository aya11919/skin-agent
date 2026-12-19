"""
===============================================================
  SKIN AGENT - Étape 5 : Entraînement du CNN (HAM10000)
  - Charge train / val / test préparés à l'étape 4
  - Applique les poids de classes (cancer_class_weights.json)
  - Sauvegarde le meilleur modèle (F1 macro sur val)
  - Évalue sur le jeu de test (rapport + matrice de confusion)
===============================================================
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(r"C:\Users\dell\Desktop\skin_agent")
sys.path.insert(0, str(ROOT))

from configs.config import (
    BACKBONE,
    BATCH_SIZE,
    CANCER_CLASS_NAMES,
    CHECKPOINTS_DIR,
    CLEANED_DIR,
    DEVICE,
    FREEZE_BASE,
    IMG_SIZE,
    LEARNING_RATE,
    LOGS_DIR,
    NUM_CANCER_CLASSES,
    NUM_EPOCHS,
    PRETRAINED,
    RANDOM_SEED,
    WEIGHT_DECAY,
)
from src.data.dataset import SkinLesionDataset, get_transforms
from src.models.cnn import build_cnn


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_class_weights(weights_path: Path) -> torch.Tensor:
    with open(weights_path, "r", encoding="utf-8") as f:
        weights_dict = json.load(f)
    weights = [weights_dict[cls] for cls in CANCER_CLASS_NAMES]
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: str,
    is_train: bool,
) -> tuple[float, float, list[int], list[int]]:
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False, desc="Train" if is_train else "Eval"):
            images = images.to(device)
            labels = labels.to(device)

            if is_train and optimizer is not None:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, f1, all_labels, all_preds


def save_confusion_matrix(y_true: list[int], y_pred: list[int], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CANCER_CLASS_NAMES,
        yticklabels=CANCER_CLASS_NAMES,
        ax=ax,
    )
    ax.set_title("Matrice de confusion — Test HAM10000", fontweight="bold")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main() -> None:
    set_seed(RANDOM_SEED)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"  ENTRAÎNEMENT CNN ({BACKBONE}) — Device : {DEVICE}")
    print("=" * 60)

    tfms = get_transforms(IMG_SIZE)
    train_ds = SkinLesionDataset(CLEANED_DIR / "cancer_train.csv", transform=tfms["train"])
    val_ds = SkinLesionDataset(CLEANED_DIR / "cancer_val.csv", transform=tfms["eval"])
    test_ds = SkinLesionDataset(CLEANED_DIR / "cancer_test.csv", transform=tfms["eval"])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_cnn(
        num_classes=NUM_CANCER_CLASSES,
        backbone=BACKBONE,
        pretrained=PRETRAINED,
        freeze_base=FREEZE_BASE,
    ).to(DEVICE)

    class_weights = load_class_weights(CLEANED_DIR / "cancer_class_weights.json").to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_f1 = 0.0
    best_ckpt = CHECKPOINTS_DIR / f"{BACKBONE}_cancer_best.pth"
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_f1, _, _ = run_epoch(model, train_loader, criterion, optimizer, DEVICE, is_train=True)
        va_loss, va_f1, _, _ = run_epoch(model, val_loader, criterion, None, DEVICE, is_train=False)
        scheduler.step(va_f1)

        history.append({"epoch": epoch, "train_loss": tr_loss, "train_f1": tr_f1, "val_loss": va_loss, "val_f1": va_f1})
        print(f"Epoch {epoch:02d}/{NUM_EPOCHS} | Train Loss: {tr_loss:.4f} F1: {tr_f1:.4f} | Val Loss: {va_loss:.4f} F1: {va_f1:.4f}")

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            torch.save(model.state_dict(), best_ckpt)
            print(f"   💾 Nouveau meilleur modèle sauvegardé (Val F1 = {best_val_f1:.4f})")

    # Sauvegarder l'historique
    with open(LOGS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Évaluation finale sur Test avec le meilleur modèle
    print("\n" + "=" * 60)
    print("  ÉVALUATION FINALE SUR LE JEU DE TEST")
    print("=" * 60)
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
    te_loss, te_f1, y_true, y_pred = run_epoch(model, test_loader, criterion, None, DEVICE, is_train=False)
    print(f"Test Loss : {te_loss:.4f} | Test Macro F1 : {te_f1:.4f}\n")
    report = classification_report(y_true, y_pred, target_names=CANCER_CLASS_NAMES, digits=4)
    print(report)

    with open(LOGS_DIR / "test_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Test Loss: {te_loss:.4f} | Test Macro F1: {te_f1:.4f}\n\n")
        f.write(report)

    save_confusion_matrix(y_true, y_pred, LOGS_DIR / "confusion_matrix_test.png")
    print(f"\n✅ Entraînement terminé ! Modèle : {best_ckpt}")


if __name__ == "__main__":
    main()
