"""
===============================================================
  SKIN AGENT - Module OCR & Normalisation INCI
  Lit le texte d'une photo d'étiquette cosmétique et extrait
  la liste des ingrédients normalisés.
===============================================================
"""

import io
import re
from typing import Any

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

_OCR_ENGINE: RapidOCR | None = None

# Exemples d'actifs / ingrédients notables pour un premier repérage
KNOWN_ACTIVES = {
    "NIACINAMIDE": "Apaisant, régule le sébum et renforce la barrière cutanée.",
    "SALICYLIC ACID": "BHA exfoliant, désobstrue les pores (acné). Déconseillé en cas d'allergie à l'aspirine.",
    "RETINOL": "Rétinoïde anti-acné / anti-âge. Contre-indiqué pendant la grossesse.",
    "BENZOYL PEROXIDE": "Antibactérien contre l'acné. Peut irriter ou blanchir les textiles.",
    "GLYCOLIC ACID": "AHA exfoliant. Peut être irritant sur peau sensible.",
    "HYALURONIC ACID": "Hydratant.",
    "SODIUM HYALURONATE": "Forme d'acide hyaluronique hydratante.",
    "ZINC PCA": "Séborégulateur, adapté aux peaux à tendance acnéique.",
    "AZELAIC ACID": "Anti-inflammatoire et anti-taches.",
    "PANTHENOL": "Apaisant et réparateur (vitamine B5).",
    "CERAMIDE": "Répare la barrière cutanée.",
    "PARFUM": "Parfum — potentiel irritant / allergène sur peau sensible.",
    "FRAGRANCE": "Parfum — potentiel irritant / allergène sur peau sensible.",
    "ALCOHOL DENAT": "Alcool dénaturé — peut assécher ou irriter la peau.",
}


def get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def extract_text_from_bytes(image_bytes: bytes) -> list[str]:
    """Extrait les lignes de texte détectées depuis les octets d'une image."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)
    engine = get_ocr_engine()
    result, _ = engine(img_np)
    if not result:
        return []
    return [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]


def parse_inci_ingredients(lines: list[str]) -> list[str]:
    """Nettoie le texte OCR et découpe la liste des ingrédients INCI."""
    full_text = " ".join(lines)
    # Si le mot INGREDIENTS apparaît, on coupe à partir de là
    match = re.search(r"ingr[eé]dients?\s*[:\-]?\s*", full_text, flags=re.IGNORECASE)
    target = full_text[match.end():] if match else full_text

    # Nettoyage des retours à la ligne / puces et découpe par virgule ou point-virgule
    target = re.sub(r"[•|·\n\r]+", ",", target)
    raw_items = re.split(r"[,;]+", target)

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        norm = re.sub(r"\s+", " ", item).strip(" .:-()[]{}")
        if len(norm) < 2:
            continue
        upper = norm.upper()
        if upper not in seen:
            seen.add(upper)
            cleaned.append(upper)
    return cleaned


def analyze_label_bytes(image_bytes: bytes) -> dict[str, Any]:
    """Pipeline complet OCR + normalisation INCI + repérage rapide."""
    lines = extract_text_from_bytes(image_bytes)
    ingredients = parse_inci_ingredients(lines)

    detected_highlights = []
    for ing in ingredients:
        for known, note in KNOWN_ACTIVES.items():
            if known in ing:
                detected_highlights.append({"ingredient": ing, "note": note})
                break

    return {
        "raw_lines": lines,
        "ingredients_count": len(ingredients),
        "ingredients": ingredients,
        "highlights": detected_highlights,
    }
