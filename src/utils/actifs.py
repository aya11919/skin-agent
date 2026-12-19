"""
===============================================================
  SKIN AGENT - Moteur de recommandation d'actifs
  Utilise le catalogue d'exemples data/skincare_ingredients.csv
  + applique les garde-fous de sécurité (grossesse, allergies).
===============================================================
"""

import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(r"C:\Users\dell\Desktop\skin_agent")
sys.path.insert(0, str(ROOT))

from configs.config import SKINCARE_INGREDIENTS_CSV
from src.utils.garde_fous import MEDICAL_DISCLAIMER, check_ingredients_safety

_DF_ACTIFS: pd.DataFrame | None = None


def load_actifs_db() -> pd.DataFrame:
    global _DF_ACTIFS
    if _DF_ACTIFS is None:
        if not Path(SKINCARE_INGREDIENTS_CSV).is_file():
            raise FileNotFoundError(
                f"Catalogue d'actifs introuvable : {SKINCARE_INGREDIENTS_CSV}. "
                "Restaurez data/skincare_ingredients.csv avant d'utiliser les recommandations."
            )
        _DF_ACTIFS = pd.read_csv(SKINCARE_INGREDIENTS_CSV)
        required = {
            "Age_Group", "Skin_Type", "Skin_Subtype", "Internal_Type",
            "Concern", "Sensitivity", "Ingredients", "Concentrations", "Effects",
        }
        missing = required.difference(_DF_ACTIFS.columns)
        if missing:
            raise ValueError(
                "Colonnes manquantes dans le catalogue d'actifs : "
                + ", ".join(sorted(missing))
            )
    return _DF_ACTIFS


def get_filter_options() -> dict[str, list[str]]:
    df = load_actifs_db()
    return {
        "age_groups": df["Age_Group"].unique().tolist(),
        "skin_types": df["Skin_Type"].unique().tolist(),
        "concerns": sorted(df["Concern"].unique().tolist()),
    }


def recommend_actives(
    age_group: str,
    skin_type: str,
    concern: str,
    sensitive_skin: bool = False,
    pregnant: bool = False,
    allergies: list[str] | None = None,
    vision_alert: bool = False,
    limit: int = 5,
) -> dict[str, Any]:
    """Recommande des combinaisons d'actifs adaptées au profil, avec garde-fous."""
    if vision_alert:
        return {
            "allowed": False,
            "reason": (
                "Alerte lésion suspecte active : aucune recommandation d'actifs ou de "
                "produits n'est autorisée. Consultez un dermatologue."
            ),
            "recommendations": [],
            "disclaimer": MEDICAL_DISCLAIMER,
        }

    df = load_actifs_db()
    sens_str = "Yes" if sensitive_skin else "No"

    subset = df[
        (df["Age_Group"] == age_group)
        & (df["Skin_Type"].str.lower() == skin_type.strip().lower())
        & (df["Sensitivity"] == sens_str)
        & (df["Concern"].str.lower() == concern.strip().lower())
    ]

    # Repli souple si aucune correspondance exacte sur Sensitivity/Age_Group
    if subset.empty:
        subset = df[
            (df["Skin_Type"].str.lower() == skin_type.strip().lower())
            & (df["Concern"].str.lower() == concern.strip().lower())
        ]

    recommendations = []
    for _, row in subset.iterrows():
        ingredients_list = [x.strip() for x in str(row["Ingredients"]).split("+")]
        safety = check_ingredients_safety(
            ingredients_list,
            pregnant=pregnant,
            allergies=allergies,
            sensitive_skin=sensitive_skin,
        )
        if not safety["is_compatible"]:
            continue

        recommendations.append({
            "skin_subtype": row["Skin_Subtype"],
            "internal_type": row["Internal_Type"],
            "ingredients": ingredients_list,
            "concentrations": [x.strip() for x in str(row["Concentrations"]).split("+")],
            "effects": row["Effects"],
            "warnings": safety["warnings"],
        })
        if len(recommendations) >= limit:
            break

    return {
        "allowed": True,
        "count": len(recommendations),
        "profile": {
            "age_group": age_group,
            "skin_type": skin_type,
            "sensitive_skin": sensitive_skin,
            "concern": concern,
            "pregnant": pregnant,
            "allergies": allergies or [],
        },
        "recommendations": recommendations,
        "disclaimer": MEDICAL_DISCLAIMER,
    }
