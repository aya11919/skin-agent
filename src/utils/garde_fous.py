"""
===============================================================
  SKIN AGENT - Garde-fous de sécurité (Règles déterministes)
  Conforme au cahier des charges (F12 & Section 10) :
  - Lésion suspecte : aucun produit recommandé + orientation dermatologue
  - Grossesse : blocage des actifs contre-indiqués (Rétinol, Acide salicylique...)
  - Allergies : exclusion des ingrédients déclarés
  - Confiance faible : avertissement mode hors dataset
  - Avertissement médical systématique
===============================================================
"""

from typing import Any

MEDICAL_DISCLAIMER = (
    "Cet outil est un assistant d'orientation et ne remplace en aucun cas "
    "un avis médical ni un diagnostic réalisé par un dermatologue."
)

# Actifs à éviter / contre-indiqués pendant la grossesse (principe de précaution)
PREGNANCY_CONTRAINDICATED = {
    "RETINOL",
    "RETINOID",
    "TRETINOIN",
    "ADAPALENE",
    "SALICYLIC ACID",
    "HYDROQUINONE",
}


def check_vision_guardrails(vision_result: dict[str, Any]) -> dict[str, Any]:
    """Applique les garde-fous sur la sortie du modèle CNN."""
    alert = bool(vision_result.get("alert_dermatologist", False))
    conf = float(vision_result.get("confidence", 0.0))

    if alert:
        return {
            "allow_product_recommendation": False,
            "status": "ALERTE_DERMATOLOGUE",
            "message": (
                "Lésion potentiellement suspecte détectée. Par mesure de sécurité, "
                "aucun produit cosmétique n'est recommandé. Veuillez consulter un dermatologue."
            ),
            "disclaimer": MEDICAL_DISCLAIMER,
        }

    if conf < 0.50:
        return {
            "allow_product_recommendation": True,
            "status": "HORS_DATASET_PROBABLE",
            "message": (
                "Confiance faible (< 50 %). L'image sort probablement du domaine "
                "d'entraînement : réponse prudente recommandée."
            ),
            "disclaimer": MEDICAL_DISCLAIMER,
        }

    return {
        "allow_product_recommendation": True,
        "status": "OK",
        "message": "Aucune alerte critique détectée par le module de vision.",
        "disclaimer": MEDICAL_DISCLAIMER,
    }


def check_ingredients_safety(
    ingredients: list[str],
    pregnant: bool = False,
    allergies: list[str] | None = None,
    sensitive_skin: bool = False,
) -> dict[str, Any]:
    """Vérifie la compatibilité d'une liste d'ingrédients avec le profil utilisateur."""
    allergies_norm = [a.strip().upper() for a in (allergies or []) if a.strip()]
    blocked: list[dict[str, str]] = []
    warnings: list[str] = []

    for ing in ingredients:
        ing_up = ing.strip().upper()

        if pregnant:
            for contra in PREGNANCY_CONTRAINDICATED:
                if contra in ing_up:
                    blocked.append({
                        "ingredient": ing,
                        "reason": f"Contre-indiqué / déconseillé pendant la grossesse ({contra}).",
                    })

        for alg in allergies_norm:
            if alg in ing_up:
                blocked.append({
                    "ingredient": ing,
                    "reason": f"Allergène déclaré par l'utilisateur ({alg}).",
                })

        if sensitive_skin and ("PARFUM" in ing_up or "FRAGRANCE" in ing_up or "ALCOHOL DENAT" in ing_up):
            warnings.append(f"{ing} : potentiellement irritant sur peau sensible.")

    return {
        "is_compatible": len(blocked) == 0,
        "blocked": blocked,
        "warnings": warnings,
        "disclaimer": MEDICAL_DISCLAIMER,
    }
