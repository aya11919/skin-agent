"""Affiche et enregistre le masque prédit en superposition sur une photo."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.segmentation import has_problem, load_model, predict_mask


def main():
    """Charge le modèle, prédit le masque et ouvre un affichage comparatif."""
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    default_model = root / "models/unet_skin_finetuned_v2.pth"
    if not default_model.is_file():
        default_model = root / "models/unet_skin_finetuned.pth"
    if not default_model.is_file():
        default_model = root / "models/pretrained_acne_unet_mobilenet_v2.pth"
    parser.add_argument("--image", type=Path, required=True, help="Photo à analyser")
    parser.add_argument(
        "--model", type=Path, default=default_model,
        help="Par défaut, utilise le modèle affiné s'il existe, sinon le pré-entraîné.",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Seuil facultatif entre 0 et 1. Plus bas = zones plus faciles à afficher, mais plus de faux positifs.",
    )
    parser.add_argument("--output", type=Path, default=root / "outputs/segmentation_overlay.png")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Photo introuvable : {args.image}")
    if not args.model.is_file():
        parser.error(
            f"Modèle introuvable : {args.model}. Entraînez d'abord le U-Net avec train.py "
            "après avoir fourni des masques annotés dans data/segmentation/masks."
        )
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold doit être compris entre 0 et 1.")
    load_model(args.model)
    with Image.open(args.image) as opened:
        image = opened.convert("RGB")
    mask = predict_mask(image, threshold=args.threshold)
    # Une petite lésion d'acné peut occuper bien moins de 1 % de la photo.
    detected, percentage = has_problem(mask, seuil=0.0001)
    print(f"Zone détectée : {'oui' if detected else 'non'}")
    print(f"Surface masquée : {percentage:.2f} %")

    overlay = np.asarray(image).copy()
    overlay[mask > 0] = (
        0.55 * overlay[mask > 0] + 0.45 * np.array([255, 45, 70])
    ).astype(np.uint8)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("Photo originale")
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Masque prédit")
    axes[2].imshow(overlay)
    axes[2].set_title("Superposition")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Image résultat enregistrée : {args.output}")
    plt.show()


if __name__ == "__main__":
    main()
