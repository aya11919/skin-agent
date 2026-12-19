"""Filtrage du catalogue de produits et adaptateur pour l'interface web."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRODUCTS_CSV = PROJECT_ROOT / "data" / "products.csv"
REQUIRED_COLUMNS = {
    "nom",
    "marque",
    "type",
    "problème_ciblé",
    "ingrédients",
    "prix",
}


def _normalize(value: object) -> str:
    """Normalise les accents et la casse pour comparer les problèmes."""
    text = str(value or "").strip().casefold()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(text.split())


def load_products(products_csv: str | Path = DEFAULT_PRODUCTS_CSV) -> pd.DataFrame:
    """Charge le catalogue CSV et vérifie ses colonnes obligatoires."""
    csv_path = Path(products_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Catalogue introuvable : {csv_path}")

    products = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS - set(products.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Colonnes manquantes dans le catalogue : {missing_text}")

    products["prix"] = pd.to_numeric(products["prix"], errors="coerce")
    return products


def _problem_terms(problem: str) -> list[str]:
    """Convertit les libellés français/anglais de l'interface en termes CSV."""
    query = _normalize(problem)
    if not query:
        return []

    if any(term in query for term in ("tache", "dark spot", "hyperpigmentation", "pigmentation")):
        return ["tache", "hyperpigmentation", "marque post acne", "teint irregulier"]
    if any(term in query for term in ("dark circle", "cerne", "poche")):
        return ["cerne", "poche"]
    if any(term in query for term in ("point noir", "point blanc", "comedon", "blackhead", "whitehead")):
        return ["point noir", "point blanc", "comedon", "blackhead", "whitehead"]
    if any(term in query for term in ("acne", "bouton", "imperfection", "blemish")):
        return ["acne", "bouton", "imperfection", "blemish"]
    if any(term in query for term in ("rougeur", "redness", "irritation")):
        return ["rougeur", "redness", "irritation", "peau sensible"]
    if any(term in query for term in ("secheresse", "deshydratation", "tiraillement", "dryness")):
        return ["secheresse", "deshydratation", "tiraillement", "dryness"]
    if any(term in query for term in ("soleil", "sun tan", "protection solaire", "spf", "sun exposure")):
        return ["protection solaire", "soleil", "spf", "sun"]
    if any(term in query for term in ("pores", "open pore", "dilate")):
        return ["pores", "sebum", "peau grasse"]
    if any(term in query for term in ("dullness", "teint terne", "eclat")):
        return ["teint terne", "eclat", "dullness"]
    if any(term in query for term in ("wrinkle", "ride", "ridule", "vieillissement")):
        return ["ride", "ridule", "signe de l'age", "aging"]
    if "mixte" in query or "combination" in query:
        return ["peau mixte", "combination"]
    if "gras" in query or "oily" in query or "sebum" in query:
        return ["peau grasse", "oily", "sebum"]
    return [query]


def _filter_dataframe(products: pd.DataFrame, problem: str) -> pd.DataFrame:
    """Filtre un DataFrame sans modifier le catalogue d'origine."""
    terms = _problem_terms(problem)
    if not terms:
        return products.iloc[0:0].copy()

    normalized_targets = products["problème_ciblé"].fillna("").map(_normalize)
    matches = normalized_targets.apply(
        lambda target: any(term in target for term in terms)
    )
    return products.loc[matches].copy().reset_index(drop=True)


def filter_products(probleme: str) -> pd.DataFrame:
    """Renvoie les produits dont « problème_ciblé » correspond au problème."""
    return _filter_dataframe(load_products(), probleme)


def _as_values(value: object) -> list[str]:
    """Convertit une allergie unique ou une liste en valeurs normalisées."""
    if isinstance(value, (list, tuple, set)):
        raw_values = list(value)
    elif value is None:
        raw_values = []
    else:
        raw_values = str(value).replace(",", ";").split(";")
    return [_normalize(item) for item in raw_values if _normalize(item)]


def recommend_products(
    problem: str,
    products_csv: str,
    user_profile: dict[str, object],
) -> list[dict[str, object]]:
    """Adapte les produits filtrés au format de réponse historique de l'interface."""
    csv_path = Path(products_csv)
    if csv_path.resolve() == DEFAULT_PRODUCTS_CSV.resolve():
        # Le parcours web passe par la même fonction publique que le test CSV.
        products = filter_products(problem)
    else:
        products = _filter_dataframe(load_products(csv_path), problem)
    avoided = _as_values(user_profile.get("allergies"))
    avoided += _as_values(user_profile.get("ingredients_a_eviter"))

    results: list[dict[str, object]] = []
    for index, row in products.iterrows():
        ingredients = str(row["ingrédients"] or "")
        normalized_ingredients = _normalize(ingredients)
        if any(item in normalized_ingredients for item in avoided):
            continue

        ingredient_list = [item.strip() for item in ingredients.split(";") if item.strip()]
        results.append(
            {
                "id": f"CAT-{index + 1:03d}",
                "nom": str(row["nom"]),
                "marque": str(row["marque"]),
                "categorie": str(row["type"]),
                "problemes_cibles": str(row["problème_ciblé"]),
                "types_peau": "",
                "ingredients_inci": ingredients,
                "actifs_cles": ", ".join(ingredient_list[:4]),
                "utilisation_info": f"Fiche du catalogue ciblant : {row['problème_ciblé']}.",
                "precautions": "Vérifiez la liste INCI sur l'emballage et demandez conseil à un professionnel en cas de doute.",
                "source_url": str(row.get("source_url", "") or ""),
                "prix": float(row["prix"]) if pd.notna(row["prix"]) else None,
                "raisons_recommandation": [
                    f"Correspondance de démonstration pour le problème « {problem.strip()} »."
                ],
            }
        )
    return results
