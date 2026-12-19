"""Segmentation binaire de zones cutanées avec un U-Net PyTorch."""

from pathlib import Path
from typing import Union

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

ImageInput = Union[str, Path, Image.Image, np.ndarray]
IMAGE_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL: torch.nn.Module | None = None
_ENCODER = "resnet34"
_PREPROCESSING = "stretch"
_THRESHOLD = 0.5


def _make_model(encoder_name: str = "resnet34") -> torch.nn.Module:
    """Construit un U-Net à une seule classe (zone à problème)."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )


def load_model(path: Union[str, Path]) -> torch.nn.Module:
    """Charge le checkpoint et mémorise le modèle pour les appels à predict_mask."""
    global _MODEL, _ENCODER, IMAGE_SIZE, _PREPROCESSING, _THRESHOLD
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint U-Net introuvable : {checkpoint_path}. "
            "Le modèle doit d'abord être entraîné avec train.py et des masques annotés. "
            "Exemple : python train.py --images data/segmentation/images "
            "--masks data/segmentation/masks"
        )
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        _ENCODER = checkpoint.get("encoder_name", "resnet34")
        state_dict = checkpoint["model_state_dict"]
        IMAGE_SIZE = int(checkpoint.get("image_size", 256))
        _PREPROCESSING = checkpoint.get("preprocessing", "stretch")
        _THRESHOLD = float(checkpoint.get("threshold", 0.5))
    else:
        state_dict = checkpoint
        # Le checkpoint public U-Net MobileNetV2 ne contient que les poids.
        _ENCODER = "mobilenet_v2" if any(
            key.startswith("encoder.features.") for key in state_dict
        ) else "resnet34"
        IMAGE_SIZE = 256
        _PREPROCESSING = "letterbox"
        _THRESHOLD = 0.5
    _MODEL = _make_model(_ENCODER).to(DEVICE)
    _MODEL.load_state_dict(state_dict)
    _MODEL.eval()
    return _MODEL


def _to_rgb(image: ImageInput) -> Image.Image:
    """Convertit une image (chemin, PIL ou tableau NumPy) en RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return opened.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("L'image doit avoir deux dimensions ou 3/4 canaux.")
    return Image.fromarray(array.astype(np.uint8)).convert("RGB")


def predict_mask(image: ImageInput, threshold: float | None = None) -> np.ndarray:
    """Prédit un masque binaire 0/1 et le remet à la taille de l'image d'origine.

    Il faut appeler load_model(path) avant cette fonction.
    """
    if _MODEL is None:
        raise RuntimeError("Aucun modèle chargé. Appelez load_model(path) d'abord.")
    original = _to_rgb(image)
    original_size = original.size
    if _PREPROCESSING == "letterbox":
        factor = min(IMAGE_SIZE / original.width, IMAGE_SIZE / original.height)
        resized_size = (
            max(1, round(original.width * factor)),
            max(1, round(original.height * factor)),
        )
        resized = original.resize(resized_size, Image.Resampling.BILINEAR)
        left = (IMAGE_SIZE - resized_size[0]) // 2
        top = (IMAGE_SIZE - resized_size[1]) // 2
        model_image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
        model_image.paste(resized, (left, top))
    else:
        model_image = original.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(model_image, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = torch.from_numpy(((array - mean) / std).transpose(2, 0, 1)).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.sigmoid(_MODEL(tensor.to(DEVICE)))
        if _PREPROCESSING == "letterbox":
            crop = probabilities[
                :, :, top:top + resized_size[1], left:left + resized_size[0]
            ]
            probabilities = torch.nn.functional.interpolate(
                crop, size=(original_size[1], original_size[0]),
                mode="bilinear", align_corners=False,
            )
        else:
            probabilities = torch.nn.functional.interpolate(
                probabilities, size=(original_size[1], original_size[0]),
                mode="bilinear", align_corners=False,
            )
    selected_threshold = _THRESHOLD if threshold is None else threshold
    if not 0 <= selected_threshold <= 1:
        raise ValueError("Le seuil de prédiction doit être compris entre 0 et 1.")
    return (probabilities[0, 0].cpu().numpy() >= selected_threshold).astype(np.uint8)


def has_problem(mask: np.ndarray, seuil: float = 0.01) -> tuple[bool, float]:
    """Retourne (problème détecté, pourcentage de pixels du masque).

    seuil est une fraction entre 0 et 1 : 0.01 signifie 1 % de la surface.
    """
    if not 0 <= seuil <= 1:
        raise ValueError("seuil doit être compris entre 0 et 1.")
    array = np.asarray(mask)
    if array.size == 0:
        raise ValueError("Le masque est vide.")
    percentage = float(np.count_nonzero(array) / array.size * 100.0)
    return percentage >= seuil * 100.0, percentage


def segment_skin(image_path: str) -> dict[str, object]:
    """Compatibilité avec l'application existante : masque et surface atteinte."""
    mask = predict_mask(image_path)
    detected, percentage = has_problem(mask)
    return {"has_problem": detected, "affected_area_percent": percentage, "mask": mask}
