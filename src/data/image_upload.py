"""Réception et validation locale des photos de peau."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}


def save_uploaded_skin_image(image_bytes: bytes, upload_dir: Path) -> dict[str, str | int]:
    """Vérifie une image reçue et la sauvegarde sous un identifiant aléatoire.

    Le nom fourni par l'utilisateur n'est jamais utilisé comme chemin de fichier.
    """
    if not image_bytes:
        raise ValueError("Le fichier est vide.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("La photo dépasse la limite de 10 Mo.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image_format = image.format or ""
            width, height = image.size
            if image_format not in SUPPORTED_FORMATS:
                raise ValueError("Format non pris en charge. Utilisez JPG, PNG ou WEBP.")
            if width < 64 or height < 64:
                raise ValueError("La photo doit mesurer au moins 64 × 64 pixels.")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("La photo a une résolution trop élevée.")
            image.verify()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Le fichier n’est pas une image lisible ou il est endommagé.") from exc

    upload_id = uuid.uuid4().hex
    destination = upload_dir / f"{upload_id}{SUPPORTED_FORMATS[image_format]}"
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(image_bytes)

    return {
        "upload_id": upload_id,
        "format": image_format,
        "width": width,
        "height": height,
        "size_bytes": len(image_bytes),
    }