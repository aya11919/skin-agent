"""
===============================================================
  SKIN AGENT - Étape 6 : Évaluation du CNN sur le jeu de Test
  Charge le meilleur checkpoint sauvegardé et génère :
  - outputs/logs/test_classification_report.txt
  - outputs/logs/confusion_matrix_test.png
===============================================================
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

ROOT = Path(r"C:\Users\dell\Desktop\skin_agent")
sys.path.insert(0, str(ROOT))

from configs.config import (
    BACKBONE,
    BATCH_SIZE,
    CANCER_CLASS_NAMES,
    CHECKPOINTS_DIR,
    CLEANED_DIR,
    DEVICE,
    IMG_SIZE,
    LOGS_DIR,
    NUM_CANCER_CLASSES,
)
from src.data.dataset import SkinLesionDataset, get_transforms
from src.models.cnn import build_cnn
from src.models.train import load_class_weights, run_epoch, save_confusion_matrix


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINTS_DIR / f"{BACKBONE}_cancer_best.pth"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {best_ckpt}")

    print("=" * 60)
    print(f"  ÉVALUATION SUR TEST ({BACKBONE}) — Device : {DEVICE}")
    print("=" * 60)

    tfms = get_transforms(IMG_SIZE)
    test_ds = SkinLesionDataset(CLEANED_DIR / "cancer_test.csv", transform=tfms["eval"])
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_cnn(
        num_classes=NUM_CANCER_CLASSES,
        backbone=BACKBONE,
        pretrained=False,
        freeze_base=False,
    ).to(DEVICE)
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE, weights_only=True))

    class_weights = load_class_weights(CLEANED_DIR / "cancer_class_weights.json").to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    te_loss, te_f1, y_true, y_pred = run_epoch(
        model, test_loader, criterion, None, DEVICE, is_train=False
    )
    print(f"\nTest Loss : {te_loss:.4f} | Test Macro F1 : {te_f1:.4f}\n")
    report = classification_report(y_true, y_pred, target_names=CANCER_CLASS_NAMES, digits=4)
    print(report)

    report_path = LOGS_DIR / "test_classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Checkpoint: {best_ckpt.name}\n")
        f.write(f"Test Loss: {te_loss:.4f} | Test Macro F1: {te_f1:.4f}\n\n")
        f.write(report)

    cm_path = LOGS_DIR / "confusion_matrix_test.png"
    save_confusion_matrix(y_true, y_pred, cm_path)

    print(f"[SAVE] Rapport → {report_path}")
    print(f"[SAVE] Matrice de confusion → {cm_path}")
    print("\n✅ Évaluation terminée !")


if __name__ == "__main__":
    main()
