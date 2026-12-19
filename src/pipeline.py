"""Orchestre la segmentation, l'OCR et les suggestions du catalogue."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.llm import DISCLAIMER, evaluate_product, recommend_products
from src.ocr import extract_ingredients
from src.recommender import filter_products
from src.segmentation import has_problem, load_model, predict_mask


PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOADED_MODEL_PATH: Path | None = None
_LOADED_MODEL_MTIME: int | None = None


def resolve_model_path(models_dir: str | Path | None = None) -> Path:
    """Choisit le checkpoint d'acné disponible, du plus récent au modèle public."""
    directory = Path(models_dir) if models_dir else PROJECT_ROOT / "models"
    candidates = (
        directory / "unet_skin_finetuned_v2.pth",
        directory / "unet_skin_finetuned.pth",
        directory / "unet_skin_best.pth",
        directory / "pretrained_acne_unet_mobilenet_v2.pth",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Aucun modèle de segmentation trouvé dans {directory}. "
        "Placez un checkpoint .pth dans models/."
    )


def _as_pil_image(image: Any) -> Image.Image:
    """Convertit un fichier uploadé, des octets ou une image PIL en RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, bytes):
        with Image.open(BytesIO(image)) as opened:
            return opened.convert("RGB")
    if hasattr(image, "getvalue"):
        return _as_pil_image(image.getvalue())
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return opened.convert("RGB")
    raise TypeError("L'image doit être un fichier uploadé, des octets, un chemin ou une image PIL.")


def _ensure_model_loaded(model_path: str | Path) -> None:
    """Charge le modèle une fois et le recharge si le checkpoint a changé."""
    global _LOADED_MODEL_PATH, _LOADED_MODEL_MTIME
    path = Path(model_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {path}")
    mtime = path.stat().st_mtime_ns
    if path != _LOADED_MODEL_PATH or mtime != _LOADED_MODEL_MTIME:
        load_model(path)
        _LOADED_MODEL_PATH = path
        _LOADED_MODEL_MTIME = mtime


def make_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Superpose en rouge les pixels du masque sur la photo d'origine."""
    original = np.asarray(image.convert("RGB"), dtype=np.float32)
    selected = np.asarray(mask).astype(bool)
    if selected.shape != original.shape[:2]:
        raise ValueError("Le masque et la photo doivent avoir la même taille.")
    overlay = original.copy()
    red = np.zeros_like(original)
    red[:, :, 0] = 255
    overlay[selected] = 0.55 * original[selected] + 0.45 * red[selected]
    return Image.fromarray(overlay.clip(0, 255).astype(np.uint8))


def analyze_skin_image(
    skin_image: Any,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Segmente la photo et retourne le masque, la superposition et la surface."""
    image = _as_pil_image(skin_image)
    checkpoint = Path(model_path) if model_path else resolve_model_path()
    _ensure_model_loaded(checkpoint)
    mask = predict_mask(image)
    detected, surface_percent = has_problem(mask)
    return {
        "image": image,
        "mask": mask,
        "overlay": make_overlay(image, mask),
        "has_problem": detected,
        "surface_percent": surface_percent,
        "status": "choice_required" if detected else "no_problem",
        "disclaimer": DISCLAIMER,
    }


def process_product_choice(
    problem: str,
    has_existing_product: bool,
    product_image: Any | None = None,
) -> dict[str, Any]:
    """Lance l'OCR et l'évaluation, ou filtre puis recommande le catalogue."""
    if has_existing_product:
        if product_image is None:
            return {
                "status": "needs_product_photo",
                "message": "Ajoutez une photo nette de la liste INCI au dos du produit.",
                "disclaimer": DISCLAIMER,
            }
        ingredients = extract_ingredients(product_image)
        if not ingredients:
            return {
                "status": "ingredients_not_found",
                "ingredients": [],
                "message": "Aucune liste INCI fiable reconnue. Essayez une photo plus nette ou rapprochée.",
                "disclaimer": DISCLAIMER,
            }
        evaluation = evaluate_product(ingredients, problem)
        return {
            "status": "product_evaluated",
            "ingredients": ingredients,
            "evaluation": evaluation,
            "disclaimer": DISCLAIMER,
        }

    products_df = filter_products(problem)
    recommendation_result = recommend_products(problem, products_df)
    products = recommendation_result.get("produits", [])
    return {
        "status": "products_recommended" if products else "no_products",
        "recommendations": products,
        "message": recommendation_result.get("message", ""),
        "disclaimer": recommendation_result.get("avertissement", DISCLAIMER),
    }


def run_pipeline(
    skin_image: Any,
    has_existing_product: bool | None = None,
    product_image: Any | None = None,
    problem: str = "acné",
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Exécute segmentation puis, si nécessaire, le parcours produit demandé.

    Si ``has_existing_product`` vaut ``None``, le résultat contient le masque et
    ``status='choice_required'`` afin que l'interface pose la question à l'usager.
    """
    result = analyze_skin_image(skin_image, model_path=model_path)
    if not result["has_problem"] or has_existing_product is None:
        return result
    product_result = process_product_choice(
        problem=problem,
        has_existing_product=has_existing_product,
        product_image=product_image,
    )
    return {**result, **product_result}
