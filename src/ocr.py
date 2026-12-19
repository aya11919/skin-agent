"""Extraction des ingrédients INCI depuis une photo d'emballage avec EasyOCR."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import cv2
import easyocr
import numpy as np
from PIL import Image


_READER: easyocr.Reader | None = None
_INGREDIENTS_HEADING = re.compile(
    r"\b(?:ingredients?|ingr[eé]dients?|inci|composition)\b", re.IGNORECASE
)
_NEXT_SECTION = re.compile(
    r"\b(?:mode d'emploi|conseils d'utilisation|directions?|how to use|"
    r"utilisation|application|warnings?|pr[eé]cautions?|storage|conservation|"
    r"distributed by|made in|lot|batch|best before|net contents)\b",
    re.IGNORECASE,
)
_PLACEHOLDER_TEXT = re.compile(
    r"\b(?:lorem|ipsum|sit amet|consectetur|consectetuer|adipiscing|nonummy|"
    r"nibh|shutterstock|stock photo|stock image|image id)\b|www\.",
    re.IGNORECASE,
)


def _get_reader() -> easyocr.Reader:
    """Crée le lecteur une seule fois et conserve ses poids dans ``models/easyocr``."""
    global _READER
    if _READER is None:
        model_cache = Path(__file__).resolve().parent.parent / "models" / "easyocr"
        user_network_cache = model_cache / "user_network"
        _READER = easyocr.Reader(
            ["fr", "en"],
            gpu=False,
            verbose=False,
            model_storage_directory=str(model_cache),
            user_network_directory=str(user_network_cache),
        )
    return _READER


def _to_bgr(image: str | Path | bytes | Image.Image | np.ndarray) -> np.ndarray:
    """Convertit un chemin, des octets, une image PIL ou un tableau OpenCV en BGR."""
    if isinstance(image, (str, Path)):
        # imdecode + fromfile fonctionne aussi avec les chemins Windows accentués.
        encoded = np.fromfile(str(image), dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"Image introuvable ou illisible : {image}")
        return decoded

    if isinstance(image, bytes):
        decoded = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("Les octets fournis ne contiennent pas une image lisible.")
        return decoded

    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("L'image fournie est vide.")
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 3:
            return image.copy()  # Un tableau NumPy est supposé être au format BGR OpenCV.
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    raise TypeError("image doit être un chemin, des octets, une image PIL ou un tableau OpenCV.")


def _preprocess(image: str | Path | bytes | Image.Image | np.ndarray) -> np.ndarray:
    """Passe en gris, renforce le contraste, débruite et ajoute une bordure."""
    bgr = _to_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # CLAHE améliore les petits caractères lorsque l'étiquette est peu contrastée.
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    denoised = cv2.fastNlMeansDenoising(
        contrast, None, h=10, templateWindowSize=7, searchWindowSize=21
    )

    # Agrandit les photos trop petites pour rendre les caractères plus lisibles.
    if denoised.shape[0] < 1200:
        scale = min(2.0, 1200 / denoised.shape[0])
        denoised = cv2.resize(
            denoised,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    return cv2.copyMakeBorder(
        denoised, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255
    )


def _text_lines(preprocessed: np.ndarray) -> list[str]:
    """Lit le texte et le remet dans l'ordre haut-bas, gauche-droite."""
    results = _get_reader().readtext(
        preprocessed,
        detail=1,
        paragraph=False,
        decoder="greedy",
        text_threshold=0.4,
        low_text=0.3,
        contrast_ths=0.05,
        adjust_contrast=0.7,
    )
    ordered = sorted(
        results,
        key=lambda item: (
            min(point[1] for point in item[0]),
            min(point[0] for point in item[0]),
        ),
    )
    return [str(item[1]).strip() for item in ordered if str(item[1]).strip()]


def _ingredient_section(lines: list[str]) -> str:
    """Retourne le texte entre le titre Ingrédients/INCI et la section suivante."""
    start_index = next(
        (index for index, line in enumerate(lines) if _INGREDIENTS_HEADING.search(line)),
        None,
    )
    if start_index is None:
        return ""

    collected: list[str] = []
    for index in range(start_index, len(lines)):
        line = lines[index]
        if index == start_index:
            heading = _INGREDIENTS_HEADING.search(line)
            line = line[heading.end() :] if heading else line
            # Le titre peut apparaître sous la forme « Ingredients / INCI: ».
            line = re.sub(
                r"^\s*[/|:：\-–—]*\s*(?:ingredients?|ingr[eé]dients?|inci|composition)\b\s*[:：\-–—]*\s*",
                "",
                line,
                flags=re.IGNORECASE,
            )

        next_section = _NEXT_SECTION.search(line)
        if next_section:
            line = line[: next_section.start()]
            if line.strip():
                collected.append(line)
            break
        if line.strip():
            collected.append(line)

    return " ".join(collected)


def extract_ingredients(image: str | Path | bytes | Image.Image | np.ndarray) -> list[str]:
    """Lit la zone « Ingrédients / Ingredients / INCI » et renvoie les ingrédients.

    ``image`` peut être le chemin d'un fichier, des octets, une image PIL, ou un
    tableau NumPy au format BGR d'OpenCV. Une image sans titre d'ingrédients
    reconnu renvoie une liste vide au lieu de traiter tout le texte comme INCI.
    """
    try:
        prepared = _preprocess(image)
    except OSError as exc:
        raise ValueError("Impossible d'ouvrir la photo de l'emballage.") from exc

    section = _ingredient_section(_text_lines(prepared))
    if not section:
        return []
    # Refuse les maquettes et photos de banque d'images au lieu de les déclarer compatibles.
    if _PLACEHOLDER_TEXT.search(section):
        return []

    # Les emballages séparent les INCI par virgules, points-virgules ou puces.
    parts = re.split(r"[,;•·]+", section)
    ingredients: list[str] = []
    for part in parts:
        cleaned = re.sub(r"^[\s:：\-–—*•·]+|[\s:：\-–—*•·]+$", "", part)
        cleaned = " ".join(cleaned.split())
        if cleaned and _INGREDIENTS_HEADING.search(cleaned) is None:
            ingredients.append(cleaned.upper())

    return ingredients
