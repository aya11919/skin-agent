"""Évaluation et suggestions cosmétiques via un modèle Groq configuré.

Les résultats sont des informations générales et ne remplacent pas l'avis
d'un dermatologue. Le modèle ne pose pas de diagnostic médical.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from groq import Groq


load_dotenv()

DISCLAIMER = (
    "Ces conseils sont informatifs et ne remplacent pas l'avis d'un dermatologue."
)
DEFAULT_MODEL = "qwen/qwen3.8-27b"
PLACEHOLDER_MARKERS = ("demo", "fictif", "exemple", "sample", "placeholder")


class LLMError(RuntimeError):
    """Erreur de configuration, d'appel API ou de réponse du modèle."""


def chat_assistant(messages: list[dict[str, str]]) -> dict[str, str]:
    """Répond à une conversation courte avec Groq, en privilégiant le français.

    Le chatbot peut traiter des questions générales et de soin de la peau. Il ne
    pose pas de diagnostic et oriente vers un professionnel lorsque la situation
    peut nécessiter un avis médical.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("Écrivez une question avant d'envoyer le message.")

    cleaned: list[dict[str, str]] = []
    for item in messages[-12:]:
        if not isinstance(item, dict):
            raise ValueError("L'historique de conversation est invalide.")
        role = str(item.get("role", ""))
        content = str(item.get("content", "")).strip()
        if role not in {"user", "assistant"}:
            raise ValueError("Le rôle d'un message du chat est invalide.")
        if not content:
            continue
        if len(content) > 3000:
            raise ValueError("Un message du chat dépasse la limite de 3 000 caractères.")
        cleaned.append({"role": role, "content": content})

    if not cleaned or cleaned[-1]["role"] != "user":
        raise ValueError("Le dernier message doit être une question de l'utilisateur.")

    client, model = _client_and_model()
    system_prompt = (
        "Tu es l'assistant conversationnel de Skin Agent. Tu peux répondre aux "
        "questions générales et expliquer simplement les sujets liés à la peau, "
        "aux soins cosmétiques et à l'utilisation de cette application. Réponds "
        "dans la langue de l'utilisateur, avec des réponses claires, utiles et "
        "concises. N'invente pas des faits; signale tes incertitudes. Tu n'es pas "
        "un professionnel de santé: ne pose jamais de diagnostic, ne prescris pas "
        "de traitement et ne prétends pas qu'un cosmétique guérit une maladie. "
        "Pour les symptômes inquiétants, persistants ou qui s'aggravent, recommande "
        "un avis médical; pour une urgence, recommande les services d'urgence locaux. "
        "Ne demande pas de données personnelles inutiles."
    )
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system_prompt}, *cleaned],
            temperature=0.4,
            max_completion_tokens=800,
        )
    except Exception as exc:
        error_type = type(exc).__name__
        if error_type in {"AuthenticationError", "PermissionDeniedError"}:
            detail = "Clé Groq refusée ou modèle inaccessible. Vérifiez GROQ_API_KEY et GROQ_MODEL."
        elif error_type == "RateLimitError":
            detail = "La limite d'utilisation Groq est atteinte. Réessayez dans quelques instants."
        elif error_type in {"APIConnectionError", "APITimeoutError"}:
            detail = "Connexion à Groq impossible. Vérifiez Internet puis réessayez."
        else:
            detail = f"La réponse du chatbot a échoué ({error_type}). Vérifiez votre configuration Groq."
        raise LLMError(detail) from exc

    if not response.choices or not response.choices[0].message.content:
        raise LLMError("Groq n'a pas renvoyé de réponse. Réessayez.")
    return {
        "answer": response.choices[0].message.content.strip(),
        "avertissement": DISCLAIMER,
    }


def _client_and_model() -> tuple[Groq, str]:
    """Construit le client Groq à partir des variables d'environnement."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMError(
            "Clé Groq absente. Ajoutez GROQ_API_KEY dans le fichier .env."
        )
    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip()
    if not model:
        raise LLMError("GROQ_MODEL est vide dans le fichier .env.")
    return Groq(api_key=api_key), model


def _request_json(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Appelle Groq en mode JSON et convertit les erreurs en messages utiles."""
    client, model = _client_and_model()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_completion_tokens=900,
        )
    except Exception as exc:
        error_type = type(exc).__name__
        if error_type in {"AuthenticationError", "PermissionDeniedError"}:
            detail = (
                "Clé refusée ou accès au modèle indisponible. Vérifiez GROQ_API_KEY "
                "et les droits associés à GROQ_MODEL dans GroqCloud."
            )
        elif error_type == "RateLimitError":
            detail = "Limite Groq atteinte. Réessayez plus tard."
        elif error_type in {"APIConnectionError", "APITimeoutError"}:
            detail = "Connexion à l'API Groq impossible. Vérifiez Internet puis réessayez."
        else:
            detail = f"L'appel à Groq a échoué ({error_type}). Vérifiez le modèle et la clé API."
        raise LLMError(detail) from exc

    if not response.choices:
        raise LLMError("Groq n'a renvoyé aucun choix de réponse.")
    content = response.choices[0].message.content
    if not content:
        raise LLMError("Groq a renvoyé une réponse vide.")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise LLMError("La réponse de Groq n'est pas un JSON valide.") from exc
    if not isinstance(data, dict):
        raise LLMError("La réponse JSON de Groq doit être un objet.")
    return data


def evaluate_product(ingredients: list[str], probleme: str) -> dict[str, Any]:
    """Évalue prudemment une liste d'ingrédients pour un problème donné.

    Retourne un dictionnaire avec ``verdict`` ("adapté" ou "non adapté"),
    ``justification``, ``ingredients_a_eviter`` et un avertissement médical.
    """
    cleaned_ingredients = [str(item).strip() for item in ingredients if str(item).strip()]
    cleaned_problem = str(probleme).strip()
    if not cleaned_ingredients:
        raise ValueError("La liste d'ingrédients ne peut pas être vide.")
    if not cleaned_problem:
        raise ValueError("Le problème de peau doit être indiqué.")

    result = _request_json(
        system_prompt=(
            "Tu es un assistant d'information cosmétique prudent, pas un médecin. "
            "Évalue uniquement les ingrédients fournis et leur pertinence générale "
            "pour le problème indiqué. N'affirme pas qu'un produit soigne ou guérit. "
            "Si les données sont insuffisantes ou si une grossesse/sensibilité rend "
            "la prudence nécessaire, choisis 'non adapté' et explique brièvement. "
            "Réponds uniquement en JSON valide avec les clés: verdict (exactement "
            "'adapté' ou 'non adapté'), justification (une ou deux phrases), "
            "ingredients_a_eviter (liste de chaînes)."
        ),
        user_prompt=(
            f"Problème déclaré : {cleaned_problem}\n"
            f"Ingrédients INCI fournis : {json.dumps(cleaned_ingredients, ensure_ascii=False)}\n"
            "N'invente pas d'ingrédients absents de la liste."
        ),
    )

    verdict = str(result.get("verdict", "")).strip().casefold()
    if verdict not in {"adapté", "non adapté"}:
        raise LLMError("Le JSON Groq ne contient pas un verdict valide.")
    justification = str(result.get("justification", "")).strip()
    avoided = result.get("ingredients_a_eviter", [])
    if not isinstance(avoided, list) or not all(isinstance(item, str) for item in avoided):
        raise LLMError("Le champ ingredients_a_eviter doit être une liste de textes.")
    if not justification:
        raise LLMError("Le JSON Groq ne contient pas de justification.")

    return {
        "verdict": verdict,
        "justification": justification,
        "ingredients_a_eviter": avoided,
        "avertissement": DISCLAIMER,
    }


def recommend_products(
    probleme: str,
    produits_df: pd.DataFrame,
    user_profile: dict[str, Any] | None = None,
    image_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classe jusqu'à trois produits fournis et ajoute une explication courte.

    Les noms, marques et compositions de sortie proviennent toujours du DataFrame;
    le modèle ne peut sélectionner que les identifiants transmis dans sa requête.
    """
    cleaned_problem = str(probleme).strip()
    if not cleaned_problem:
        raise ValueError("Le problème de peau doit être indiqué.")
    if not isinstance(produits_df, pd.DataFrame):
        raise TypeError("produits_df doit être un DataFrame pandas.")

    expected_columns = {"nom", "marque", "type", "problème_ciblé", "ingrédients", "prix"}
    missing = expected_columns - set(produits_df.columns)
    if missing:
        raise ValueError("Colonnes manquantes : " + ", ".join(sorted(missing)))
    if produits_df.empty:
        return {
            "produits": [],
            "message": "Le catalogue ne contient aucun produit.",
            "avertissement": DISCLAIMER,
        }

    # N'envoyez jamais les fiches explicitement marquées comme exemples au LLM.
    product_labels = produits_df[["nom", "marque"]].fillna("").astype(str)
    label_text = product_labels.agg(" ".join, axis=1).str.casefold()
    is_placeholder = label_text.map(
        lambda label: any(marker in label for marker in PLACEHOLDER_MARKERS)
    )
    produits_df = produits_df.loc[~is_placeholder].copy()
    if produits_df.empty:
        return {
            "produits": [],
            "message": (
                "Le catalogue contient uniquement des produits fictifs de démonstration. "
                "Ajoutez des fiches de produits réels vérifiées avant de demander une recommandation."
            ),
            "avertissement": DISCLAIMER,
        }

    rows: list[dict[str, Any]] = []
    for index, row in produits_df.head(40).iterrows():
        source_url = row.get("source_url", "")
        rows.append(
            {
                "id": f"p{len(rows) + 1}",
                "nom": str(row["nom"]),
                "marque": str(row["marque"]),
                "type": str(row["type"]),
                "problème_ciblé": str(row["problème_ciblé"]),
                "types_peau": str(row.get("types_peau", "")),
                "ingrédients": str(row["ingrédients"]),
                "source_url": "" if pd.isna(source_url) else str(source_url),
            }
        )

    result = _request_json(
        system_prompt=(
            "Tu es un assistant d'information cosmétique prudent, pas un médecin. "
            "Choisis au maximum trois produits uniquement dans le catalogue fourni. "
            "Quand plusieurs fiches conviennent, varie les marques et les types de produits; "
            "évite de répéter les choix habituels si une fiche différente correspond aussi au profil. "
            "N'invente aucun produit, ingrédient ou bénéfice. N'affirme pas qu'un "
            "produit traite, soigne ou guérit un problème. L'explication doit dire "
            "uniquement que la fiche le cible selon le catalogue, sans prétendre prouver "
            "son efficacité. Prends en compte le type de peau et le profil fournis, "
            "sans inventer de compatibilité absente des fiches. Le résultat d'image est "
            "un masque indicatif d'un modèle spécialisé acné, pas un diagnostic; ne "
            "déduis ni gravité ni traitement à partir du pourcentage. Si aucune option "
            "ne convient, renvoie une liste vide. Réponds uniquement en JSON valide "
            "avec une clé 'produits', tableau "
            "d'objets contenant 'id' et 'explication'."
        ),
        user_prompt=(
            f"Problème déclaré : {cleaned_problem}\n"
            f"Profil renseigné : {json.dumps(user_profile or {}, ensure_ascii=False)}\n"
            f"Résultat de segmentation de la photo : {json.dumps(image_context or {}, ensure_ascii=False)}\n"
            f"Catalogue : {json.dumps(rows, ensure_ascii=False)}"
        ),
    )

    selections = result.get("produits")
    if not isinstance(selections, list):
        raise LLMError("Le JSON Groq ne contient pas une liste 'produits'.")
    by_id = {row["id"]: row for row in rows}
    output: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for item in selections:
        if not isinstance(item, dict):
            continue
        product_id = str(item.get("id", ""))
        explanation = str(item.get("explication", "")).strip()
        if product_id not in by_id or product_id in used_ids or not explanation:
            continue
        used_ids.add(product_id)
        output.append({**by_id[product_id], "explication": explanation})
        if len(output) == 3:
            break

    return {"produits": output, "avertissement": DISCLAIMER}


def recommend_products_from_llm(
    probleme: str,
    profile: dict[str, Any] | None = None,
    ingredients_to_avoid: list[str] | None = None,
) -> dict[str, Any]:
    """Demande à Groq trois suggestions de produits sans consulter le CSV."""
    concern = str(probleme).strip()
    if not concern:
        raise ValueError("Le problème de peau doit être indiqué.")
    result = _request_json(
        system_prompt=(
            "Tu es un assistant cosmétique prudent. Propose trois produits de soin "
            "commerciaux connus, choisis par toi-même, sans catalogue fourni. "
            "Ne pose pas de diagnostic et ne prétends pas guérir une maladie. "
            "N'invente pas de liens web ni de composition INCI complète; si le nom "
            "ou la disponibilité est incertain, indique-le dans les précautions. "
            "Respecte les allergies, la grossesse et la sensibilité indiquées; "
            "évite les ingrédients signalés. Pour chaque produit, donne nom, marque, "
            "catégorie, courte raison de pertinence, ingrédient actif connu si certain, "
            "et précautions. Réponds en JSON uniquement: {\"produits\":[{\"nom\":\"\","
            "\"marque\":\"\",\"categorie\":\"\",\"raison\":\"\","
            "\"actif\":\"\",\"precautions\":\"\"}]}"
        ),
        user_prompt=(
            f"Problème déclaré par la personne: {concern}\n"
            f"Profil: {json.dumps(profile or {}, ensure_ascii=False)}\n"
            f"Ingrédients à éviter: {json.dumps(ingredients_to_avoid or [], ensure_ascii=False)}\n"
            "Donne trois options distinctes, pas de prescription médicale."
        ),
    )
    products = result.get("produits")
    if not isinstance(products, list):
        raise LLMError("La réponse Groq ne contient pas de liste de produits.")
    clean = []
    seen = set()
    for product in products:
        if not isinstance(product, dict):
            continue
        name = str(product.get("nom", "")).strip()
        brand = str(product.get("marque", "")).strip()
        if not name or not brand or (name.casefold(), brand.casefold()) in seen:
            continue
        seen.add((name.casefold(), brand.casefold()))
        clean.append({
            "nom": name,
            "marque": brand,
            "categorie": str(product.get("categorie", "Soin visage")),
            "utilisation_info": str(product.get("raison", "Suggestion générée par le LLM.")),
            "actif": str(product.get("actif", "À vérifier sur l'emballage.")),
            "precautions": str(product.get("precautions", "Vérifiez l'INCI et demandez conseil à un professionnel.")),
            "source_url": "",
        })
        if len(clean) == 3:
            break
    return {"produits": clean, "avertissement": DISCLAIMER}
