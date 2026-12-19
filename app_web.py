"""
===============================================================
  SKIN AGENT - Interface Web complète (FastAPI)
  Onglet 1 : Reconnaissance de lésion cutanée (CNN HAM10000)
  Onglet 2 : OCR des étiquettes de produits (liste INCI + compatibilité)
  Onglet 3 : Recommandation d'actifs selon profil (skincare_ingredients.csv)
  Usage : python app_web.py
  Puis ouvrir : http://127.0.0.1:8000
===============================================================
"""

import base64
import html
import io
import sys
import os
from typing import Literal
from pathlib import Path

import torch
import torch.nn.functional as F
import cv2
import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from configs.config import CANCER_CLASSES, CANCER_CLASS_NAMES, DEVICE, IMG_SIZE
from src.data.dataset import get_transforms
from src.data.image_upload import MAX_IMAGE_BYTES, save_uploaded_skin_image
from src.models.predict import SUSPICIOUS_CLASSES, load_trained_model, predict_image
from src.utils.actifs import recommend_actives
from src.utils.garde_fous import MEDICAL_DISCLAIMER, check_ingredients_safety, check_vision_guardrails
from src.utils.ocr import KNOWN_ACTIVES
from src.utils.auth import (
    AccountError,
    authenticate_account,
    create_account,
    initialize_auth_database,
    load_or_create_session_secret,
)
from src.segmentation import has_problem, load_model as load_segmentation_model, predict_mask
from src.recommender import filter_products
from src.llm import (
    DISCLAIMER as LLM_DISCLAIMER,
    LLMError,
    PLACEHOLDER_MARKERS,
    chat_assistant as llm_chat_assistant,
    evaluate_product as llm_evaluate_product,
    recommend_products_from_llm,
    recommend_products as llm_recommend_products,
)
from src.ocr import extract_ingredients

app = FastAPI(title="Agent Skin — Peau, OCR & actifs")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SESSION_SECRET") or load_or_create_session_secret(),
    session_cookie="skin_agent_session",
    max_age=60 * 60 * 12,
    same_site="lax",
    https_only=False,
)

MODEL = None
EVAL_TRANSFORM = get_transforms(IMG_SIZE)["eval"]
LOW_CONFIDENCE_THRESHOLD = 0.50
UPLOADS_DIR = ROOT / "data" / "uploads"
SEGMENTATION_MODEL_PATH = ROOT / "models" / "unet_skin_finetuned_v2.pth"
if not SEGMENTATION_MODEL_PATH.is_file():
    SEGMENTATION_MODEL_PATH = ROOT / "models" / "unet_skin_finetuned.pth"
if not SEGMENTATION_MODEL_PATH.is_file():
    SEGMENTATION_MODEL_PATH = ROOT / "models" / "pretrained_acne_unet_mobilenet_v2.pth"
SEGMENTATION_READY = False
SEGMENTATION_ERROR = ""
SEGMENTATION_LOADED_PATH: Path | None = None
SEGMENTATION_MODEL_MTIME: int | None = None


def _refresh_segmentation_model() -> None:
    """Charge/recharge les poids si train.py a remplacé le checkpoint depuis le démarrage."""
    global SEGMENTATION_MODEL_PATH, SEGMENTATION_READY, SEGMENTATION_ERROR
    global SEGMENTATION_LOADED_PATH, SEGMENTATION_MODEL_MTIME
    candidates = [
        ROOT / "models" / "unet_skin_finetuned_v2.pth",
        ROOT / "models" / "unet_skin_finetuned.pth",
        ROOT / "models" / "pretrained_acne_unet_mobilenet_v2.pth",
    ]
    model_path = next((path for path in candidates if path.is_file()), None)
    if model_path is None:
        raise FileNotFoundError("Aucun poids de segmentation trouvé dans models/.")
    mtime = model_path.stat().st_mtime_ns
    if (not SEGMENTATION_READY or model_path != SEGMENTATION_LOADED_PATH
            or mtime != SEGMENTATION_MODEL_MTIME):
        load_segmentation_model(model_path)
        SEGMENTATION_MODEL_PATH = model_path
        SEGMENTATION_LOADED_PATH = model_path
        SEGMENTATION_MODEL_MTIME = mtime
        SEGMENTATION_READY = True
        SEGMENTATION_ERROR = ""


@app.on_event("startup")
def startup_event() -> None:
    global MODEL
    initialize_auth_database()
    MODEL = load_trained_model()
    try:
        _refresh_segmentation_model()
    except Exception as exc:
        global SEGMENTATION_READY, SEGMENTATION_ERROR
        SEGMENTATION_READY = False
        SEGMENTATION_ERROR = str(exc)
        print(f"Segmentation d'acné indisponible : {exc}")


class RecommendRequest(BaseModel):
    age_group: str
    skin_type: str
    concern: str
    sensitive_skin: bool = False
    pregnant: bool = False
    allergies: list[str] = []
    vision_alert: bool = False


class ProductCatalogRequest(BaseModel):
    problem: str = "acné"
    skin_type: Literal["Normal", "Dry", "Oily", "Combination"] = "Oily"
    sensitive_skin: bool = False
    pregnant: bool = False
    allergies: list[str] = Field(default_factory=list)
    image_detected: bool = False
    affected_area_percent: float | None = Field(default=None, ge=0, le=100)


class ProductEvaluationRequest(BaseModel):
    ingredients: list[str]
    problem: str
    sensitive_skin: bool = False
    pregnant: bool = False
    allergies: list[str] = Field(default_factory=list)


class ChatMessagePayload(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=3000)


class ChatRequest(BaseModel):
    messages: list[ChatMessagePayload] = Field(min_length=1, max_length=12)


class AuthPayload(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=1024)


async def require_authenticated_user(request: Request) -> None:
    """Bloque les API de l'application tant qu'aucune session valide n'existe."""
    if not request.session.get("user_id"):
        raise HTTPException(status_code=401, detail="Connectez-vous pour continuer.")


@app.get("/assets/login-hero.jpg")
def login_hero_image() -> FileResponse:
    """Sert le visuel de la page de connexion extrait de la maquette fournie."""
    return FileResponse(ROOT / "assets" / "login-hero.jpg", media_type="image/jpeg")


@app.get("/assets/ocr-example")
def ocr_example_image(name: str = "etiquette_test_cerave.png") -> FileResponse:
    """Fournit une image d'étiquette d'exemple pour essayer le lecteur OCR."""
    allowed = {"etiquette_test_cerave.png", "etiquette_test_acne.png", "etiquette_test_hydratant.png", "etiquette_test_sensible.png"}
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Étiquette d'exemple introuvable.")
    return FileResponse(ROOT / "data" / "ocr_examples" / name, media_type="image/png")


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> str:
    if not request.session.get("user_id"):
        return (ROOT / "templates" / "auth.html").read_text(encoding="utf-8")
    email = html.escape(str(request.session.get("email", "")), quote=True)
    authenticated_page = (ROOT / "templates" / "home.html").read_text(encoding="utf-8").replace("<!--ACCOUNT_EMAIL-->", email)
    return authenticated_page


@app.post("/api/auth/register")
def api_register(payload: AuthPayload, request: Request) -> dict:
    """Crée un compte local et ouvre une session."""
    try:
        user = create_account(payload.email, payload.password)
    except AccountError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.session.clear()
    request.session["user_id"] = user["id"]
    request.session["email"] = user["email"]
    return {"created": True, "email": user["email"]}


@app.post("/api/auth/login")
def api_login(payload: AuthPayload, request: Request) -> dict:
    """Vérifie le compte puis démarre une session authentifiée."""
    try:
        user = authenticate_account(payload.email, payload.password)
    except AccountError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.session.clear()
    request.session["user_id"] = user["id"]
    request.session["email"] = user["email"]
    return {"authenticated": True, "email": user["email"]}


@app.post("/api/auth/logout")
def api_logout(request: Request) -> dict:
    """Ferme la session courante."""
    request.session.clear()
    return {"authenticated": False}


@app.post("/api/upload-skin-image", dependencies=[Depends(require_authenticated_user)])
async def api_upload_skin_image(file: UploadFile = File(...)) -> dict:
    """Reçoit, vérifie et stocke une photo pour les prochaines étapes."""
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="La photo dépasse la limite de 10 Mo.")
    try:
        saved = save_uploaded_skin_image(content, UPLOADS_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"saved": True, **saved}


@app.post("/api/analyze-acne", dependencies=[Depends(require_authenticated_user)])
async def api_analyze_acne(file: UploadFile = File(...)) -> dict:
    """Sauvegarde une photo et retourne le masque prédit ainsi que sa superposition."""
    try:
        _refresh_segmentation_model()
    except Exception as exc:
        global SEGMENTATION_READY, SEGMENTATION_ERROR
        SEGMENTATION_READY = False
        SEGMENTATION_ERROR = str(exc)
    if not SEGMENTATION_READY:
        detail = "Modèle de segmentation non chargé."
        if SEGMENTATION_ERROR:
            detail += f" Détail : {SEGMENTATION_ERROR}"
        raise HTTPException(status_code=503, detail=detail)

    content = await file.read(MAX_IMAGE_BYTES + 1)
    try:
        saved = save_uploaded_skin_image(content, UPLOADS_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        with Image.open(io.BytesIO(content)) as opened:
            image = opened.convert("RGB")
        mask = predict_mask(image, threshold=0.30)
        detected, area_percent = has_problem(mask, seuil=0.0001)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), 8)
        region_count = max(0, component_count - 1)
        region_areas = stats[1:, cv2.CC_STAT_AREA] if region_count else []
        if not detected:
            acne_type = "Aucun problème candidat repéré"
            acne_guess = "Aucune zone candidate visible selon le modèle."
        elif region_count >= 8 and len(region_areas) and float(sorted(region_areas)[len(region_areas)//2]) < mask.size * 0.00015:
            acne_type = "Comédons possibles (points noirs ou blancs)"
            acne_guess = "Aspect de nombreuses petites zones : cela peut évoquer des comédons (points noirs ou blancs), sans certitude."
        elif region_count <= 3:
            acne_type = "Boutons inflammatoires possibles"
            acne_guess = "Aspect de quelques zones plus larges ou regroupées : cela peut évoquer des boutons inflammatoires, sans certitude."
        else:
            acne_type = "Imperfections détectées, type indéterminé"
            acne_guess = "Des zones d’imperfections sont candidates, mais leur type (comédons ou boutons inflammatoires) ne peut pas être distingué ici."

        # L'aperçu est redimensionné pour limiter la taille de la réponse web.
        preview = image.copy()
        preview.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        mask_preview = Image.fromarray((mask * 255).astype("uint8"), mode="L")
        mask_preview = mask_preview.resize(preview.size, Image.Resampling.NEAREST)
        red_layer = Image.new("RGBA", preview.size, (235, 56, 80, 0))
        red_layer.putalpha(mask_preview.point(lambda value: round(value * 0.42)))
        overlay = preview.convert("RGBA")
        overlay.alpha_composite(red_layer)

        def png_data_url(picture: Image.Image) -> str:
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG", optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"

        return {
            "saved": True,
            "upload_id": saved["upload_id"],
            "width": saved["width"],
            "height": saved["height"],
            "detected": detected,
            "estimated_problem": acne_type,
            "acne_guess": acne_guess,
            "affected_area_percent": round(area_percent, 4),
            "mask_data_url": png_data_url(mask_preview),
            "overlay_data_url": png_data_url(overlay),
            "threshold": 0.30,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analyse impossible : {exc}") from exc


@app.post("/api/predict", dependencies=[Depends(require_authenticated_user)])
async def api_predict(file: UploadFile = File(...)) -> dict:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, Exception):
        raise HTTPException(status_code=400, detail="Fichier image invalide ou corrompu")

    tensor = EVAL_TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    scores = {cls: round(float(p), 4) for cls, p in zip(CANCER_CLASS_NAMES, probs)}
    sorted_scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
    top_cls = next(iter(sorted_scores))
    top_conf = sorted_scores[top_cls]

    suspicious_score = round(sum(scores[c] for c in SUSPICIOUS_CLASSES), 4)
    alert = top_cls in SUSPICIOUS_CLASSES or suspicious_score >= 0.30

    result = {
        "predicted_class": top_cls,
        "predicted_label": CANCER_CLASSES[top_cls],
        "confidence": top_conf,
        "low_confidence": top_conf < LOW_CONFIDENCE_THRESHOLD,
        "suspicious_risk_score": suspicious_score,
        "alert_dermatologist": alert,
        "probabilities": sorted_scores,
        "labels_map": CANCER_CLASSES,
    }
    result["guardrail"] = check_vision_guardrails(result)
    result["disclaimer"] = result["guardrail"]["disclaimer"]
    return result


@app.post("/api/triage-lesion", dependencies=[Depends(require_authenticated_user)])
async def api_triage_lesion(file: UploadFile = File(...)) -> dict:
    """Triage expérimental : oriente vers un médecin sans donner de diagnostic."""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Modèle de triage non chargé.")
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="La photo dépasse la limite de 10 Mo.")
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Photo illisible.") from exc
    tensor = EVAL_TRANSFORM(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        scores = F.softmax(MODEL(tensor), dim=1).squeeze(0).cpu().tolist()
    class_scores = {cls: float(score) for cls, score in zip(CANCER_CLASS_NAMES, scores)}
    risk_score = sum(class_scores.get(cls, 0.0) for cls in SUSPICIOUS_CLASSES)
    alert = risk_score >= 0.30 or any(
        class_scores.get(cls, 0.0) >= 0.25 for cls in SUSPICIOUS_CLASSES
    )
    return {
        "status": "avis_medical_recommande" if alert else "aucun_signal_modele",
        "message": (
            "Le modèle expérimental recommande de faire examiner cette lésion par un médecin ou un dermatologue."
            if alert else
            "Le modèle n'a pas relevé de signal d'alerte sur cette image. Cela n'exclut pas un problème : consultez si la lésion change, saigne, démange ou vous inquiète."
        ),
        "disclaimer": "Triage expérimental uniquement : ce résultat ne diagnostique ni n'exclut un cancer. Une évaluation médicale est nécessaire.",
    }

@app.post("/api/ocr", dependencies=[Depends(require_authenticated_user)])
async def api_ocr(
    file: UploadFile = File(...),
    pregnant: bool = Form(False),
    sensitive_skin: bool = Form(False),
    allergies: str = Form(""),
) -> dict:
    content = await file.read()
    try:
        Image.open(io.BytesIO(content)).verify()
    except (UnidentifiedImageError, Exception):
        raise HTTPException(status_code=400, detail="Fichier image invalide ou corrompu")

    try:
        # L'OCR CPU s'exécute dans un thread séparé pour ne pas bloquer le serveur web.
        ingredients = await run_in_threadpool(extract_ingredients, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="La lecture OCR a échoué. Réessayez avec une photo plus nette.") from exc

    highlights = []
    for ingredient in ingredients:
        for known, note in KNOWN_ACTIVES.items():
            if known in ingredient:
                highlights.append({"ingredient": ingredient, "note": note})
                break

    ocr_data = {
        "raw_lines": [],
        "ingredients_count": len(ingredients),
        "ingredients": ingredients,
        "highlights": highlights,
        "message": (
            "Aucune liste INCI fiable reconnue. Utilisez une vraie photo nette et rapprochée des ingrédients au dos de l’emballage ; le texte factice d’une maquette ne peut pas être évalué."
            if not ingredients else ""
        ),
    }
    allergies_list = [a.strip() for a in allergies.split(",") if a.strip()]
    ocr_data["safety"] = check_ingredients_safety(
        ocr_data["ingredients"],
        pregnant=pregnant,
        allergies=allergies_list,
        sensitive_skin=sensitive_skin,
    )
    return ocr_data


@app.post("/api/recommend", dependencies=[Depends(require_authenticated_user)])
def api_recommend(req: RecommendRequest) -> dict:
    return recommend_actives(
        age_group=req.age_group,
        skin_type=req.skin_type,
        concern=req.concern,
        sensitive_skin=req.sensitive_skin,
        pregnant=req.pregnant,
        allergies=req.allergies,
        vision_alert=req.vision_alert,
    )


@app.post("/api/evaluate-product", dependencies=[Depends(require_authenticated_user)])
def api_evaluate_product(req: ProductEvaluationRequest) -> dict:
    """Évalue le produit puis suggère des alternatives si le verdict est négatif."""
    try:
        evaluation = llm_evaluate_product(req.ingredients, req.problem)
        safety = check_ingredients_safety(
            req.ingredients,
            pregnant=req.pregnant,
            allergies=req.allergies,
            sensitive_skin=req.sensitive_skin,
        )
        if not safety["is_compatible"]:
            evaluation["verdict"] = "non adapté"
            blocked_names = [item["ingredient"] for item in safety["blocked"]]
            evaluation["ingredients_a_eviter"] = sorted(set(
                evaluation.get("ingredients_a_eviter", []) + blocked_names
            ))
            evaluation["justification"] += (
                " La vérification de sécurité signale aussi : "
                + ", ".join(blocked_names)
                + "."
            )

        alternatives_required = evaluation["verdict"] == "non adapté"
        alternatives = None
        if alternatives_required:
            profile = {"grossesse": req.pregnant, "peau_sensible": req.sensitive_skin,
                       "allergies": req.allergies}
            generated = recommend_products_from_llm(
                req.problem, profile, evaluation.get("ingredients_a_eviter", [])
            )
            alternatives = generated["produits"]
        return {
            **evaluation,
            "safety": safety,
            "alternatives_required": alternatives_required,
            "alternatives": alternatives or [],
            "alternatives_message": "Le LLM n'a proposé aucun produit. Réessayez." if alternatives == [] else "",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def _recommend_catalog_products(
    problem: str,
    skin_type: str = "Oily",
    pregnant: bool = False,
    allergies: list[str] | None = None,
    sensitive_skin: bool = False,
    image_detected: bool = False,
    affected_area_percent: float | None = None,
) -> dict:
    """Classe les produits réels selon l'image candidate et le profil saisi."""
    image_context = {
        "module": "segmentation spécialisée acné",
        "zone_candidate_detectee": bool(image_detected),
        "surface_candidate_percent": affected_area_percent,
        "interpretation": "zone candidate uniquement, ce résultat n'est pas un diagnostic",
    }
    profile = {
        "type_peau": skin_type,
        "peau_sensible": sensitive_skin,
        "grossesse": pregnant,
        "allergies_declarees": allergies or [],
    }

    candidates = filter_products(problem)
    # Le CSV contient des fiches de démonstration : elles ne doivent jamais être proposées.
    labels = (
        candidates["nom"].fillna("").astype(str)
        + " "
        + candidates["marque"].fillna("").astype(str)
    ).str.casefold()
    placeholders = labels.map(
        lambda label: any(marker in label for marker in PLACEHOLDER_MARKERS)
    )
    candidates = candidates.loc[~placeholders].copy()

    # Si le catalogue précise les types de peau, respecter aussi ce filtre.
    skin_excluded_count = 0
    if not candidates.empty and "types_peau" in candidates.columns:
        requested_skin = {
            "Normal": {"normal", "normale"},
            "Dry": {"dry", "seche", "sèche"},
            "Oily": {"oily", "grasse", "gras"},
            "Combination": {"combination", "mixte"},
        }.get(skin_type, set())
        if requested_skin:
            matches_skin = candidates["types_peau"].fillna("").astype(str).map(
                lambda value: not value.strip()
                or bool({part.strip().casefold() for part in value.split(";")} & requested_skin)
            )
            skin_excluded_count = int((~matches_skin).sum())
            candidates = candidates.loc[matches_skin].copy()

    if candidates.empty:
        return {
            "recommendations": [],
            "message": (
                f"Aucun produit réel vérifié du catalogue ne correspond à « {problem} » "
                f"pour le type de peau « {skin_type} »."
            ),
            "blocked_count": skin_excluded_count,
            "blocked_reasons": [f"Type de peau incompatible avec {skin_excluded_count} fiche(s) du catalogue."]
            if skin_excluded_count else [],
            "warnings": [],
            "image_context": image_context,
            "disclaimer": LLM_DISCLAIMER,
        }

    compatible_indices: list[int] = []
    warnings: list[str] = []
    blocked_reasons: list[str] = []
    product_warnings: dict[tuple[str, str], list[str]] = {}

    for index, row in candidates.iterrows():
        raw_ingredients = str(row.get("ingrédients", "") or "")
        ingredients = [part.strip() for part in raw_ingredients.split(";") if part.strip()]
        safety = check_ingredients_safety(
            ingredients,
            pregnant=pregnant,
            allergies=allergies,
            sensitive_skin=sensitive_skin,
        )
        key = (str(row["nom"]), str(row["marque"]))
        product_warnings[key] = safety["warnings"]
        if not safety["is_compatible"]:
            for item in safety["blocked"]:
                reason = str(item.get("reason", "")).strip()
                if reason and reason not in blocked_reasons:
                    blocked_reasons.append(reason)
            continue
        compatible_indices.append(index)
        for warning in safety["warnings"]:
            if warning not in warnings:
                warnings.append(warning)

    safe_candidates = candidates.loc[compatible_indices].copy()
    if safe_candidates.empty:
        reason_text = " ".join(blocked_reasons)
        message = "Aucun produit réel du catalogue ne respecte les précautions de ce profil."
        if reason_text:
            message += f" Motifs détectés : {reason_text}"
        return {
            "recommendations": [],
            "message": message,
            "blocked_count": len(candidates) - len(safe_candidates) + skin_excluded_count,
            "blocked_reasons": blocked_reasons,
            "warnings": [],
            "image_context": image_context,
            "profile_summary": {"type_peau": skin_type},
            "disclaimer": LLM_DISCLAIMER,
        }

    # Faire tourner plusieurs fiches compatibles : le clic suivant peut donc
    # proposer d'autres produits du même problème, au lieu de répéter toujours
    # les premières lignes du catalogue.
    recommendation_pool = safe_candidates.sample(
        n=min(len(safe_candidates), 8)
    )
    llm_result = llm_recommend_products(
        problem,
        recommendation_pool,
        user_profile=profile,
        image_context=image_context,
    )
    recommendations = []
    for product in llm_result["produits"]:
        ingredients = str(product.get("ingrédients", ""))
        key = (str(product.get("nom", "")), str(product.get("marque", "")))
        recommendations.append({
            "nom": product["nom"],
            "marque": product["marque"],
            "categorie": product["type"],
            "actifs_cles": ", ".join(
                part.strip() for part in ingredients.split(";")[:4] if part.strip()
            ),
            "utilisation_info": product["explication"],
            "precautions": "Vérifiez la composition et demandez conseil à un professionnel de santé en cas de doute.",
            "source_url": product.get("source_url", ""),
            "raisons_recommandation": [product["explication"]],
            "warnings": product_warnings.get(key, []),
        })

    message = llm_result.get("message", "")
    if not recommendations and not message:
        message = "Aucun produit du catalogue n'a été retenu pour cette combinaison de problème et de profil."
    return {
        "recommendations": recommendations,
        "message": message,
        "blocked_count": len(candidates) - len(safe_candidates),
        "blocked_reasons": blocked_reasons,
        "warnings": warnings,
        "image_context": image_context,
        "profile_summary": {"type_peau": skin_type},
        "disclaimer": LLM_DISCLAIMER,
    }


@app.post("/api/catalog-recommendations", dependencies=[Depends(require_authenticated_user)])
def api_catalog_recommendations(req: ProductCatalogRequest) -> dict:
    """Filtre les produits compatibles puis demande un classement prudent à Groq."""
    try:
        return _recommend_catalog_products(
            problem=req.problem,
            skin_type=req.skin_type,
            pregnant=req.pregnant,
            allergies=req.allergies,
            sensitive_skin=req.sensitive_skin,
            image_detected=req.image_detected,
            affected_area_percent=req.affected_area_percent,
        )
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Impossible de préparer les recommandations du catalogue.",
        ) from exc


@app.post("/api/chat", dependencies=[Depends(require_authenticated_user)])
def api_chat(req: ChatRequest) -> dict:
    """Répond à une question générale ou cutanée avec le modèle Groq configuré."""
    try:
        messages = [item.model_dump() for item in req.messages]
        return llm_chat_assistant(messages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc




if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

