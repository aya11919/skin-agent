"""
===============================================================
  SKIN AGENT - Inférence CNN (Branche Alerte)
  Prédit la classe d'une image de lésion cutanée et indique
  si une alerte dermatologique doit être déclenchée.
  Usage : python src/models/predict.py <chemin_image>
===============================================================
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(r"C:\Users\dell\Desktop\skin_agent")
sys.path.insert(0, str(ROOT))

from configs.config import (
    BACKBONE,
    CANCER_CLASSES,
    CANCER_CLASS_NAMES,
    CHECKPOINTS_DIR,
    DEVICE,
    IMG_SIZE,
    NUM_CANCER_CLASSES,
)
from src.data.dataset import get_transforms
from src.models.cnn import build_cnn

# Classes à risque nécessitant une alerte (orientation dermatologue, sans recommandation produit)
SUSPICIOUS_CLASSES = {"mel", "bcc", "akiec"}


def load_trained_model(checkpoint_path: Path | None = None) -> torch.nn.Module:
    ckpt = checkpoint_path or (CHECKPOINTS_DIR / f"{BACKBONE}_cancer_best.pth")
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {ckpt}. Lance d'abord : python run.py --step 5_train"
        )
    model = build_cnn(
        num_classes=NUM_CANCER_CLASSES,
        backbone=BACKBONE,
        pretrained=False,
        freeze_base=False,
    )
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model


def predict_image(image_path: Path | str, model: torch.nn.Module | None = None) -> dict:
    """Retourne la prédiction, les probabilités et le statut d'alerte."""
    if model is None:
        model = load_trained_model()

    tfm = get_transforms(IMG_SIZE)["eval"]
    img = Image.open(image_path).convert("RGB")
    tensor = tfm(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    scores = {
        cls: round(float(p), 4) for cls, p in zip(CANCER_CLASS_NAMES, probs)
    }
    sorted_scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
    top_cls = next(iter(sorted_scores))
    top_conf = sorted_scores[top_cls]

    suspicious_score = round(sum(scores[c] for c in SUSPICIOUS_CLASSES), 4)
    alert = top_cls in SUSPICIOUS_CLASSES or suspicious_score >= 0.30

    return {
        "image": str(image_path),
        "predicted_class": top_cls,
        "predicted_label": CANCER_CLASSES[top_cls],
        "confidence": top_conf,
        "suspicious_risk_score": suspicious_score,
        "alert_dermatologist": alert,
        "probabilities": sorted_scores,
        "disclaimer": (
            "Outil d'orientation uniquement, ne remplace pas un avis médical."
        ),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python src/models/predict.py <chemin_image>")
        sys.exit(1)
    result = predict_image(sys.argv[1])
    print(json.dumps(result, indent=2, ensure_ascii=False))
