"""
===============================================================
  SKIN AGENT - Nettoyage de données
  Datasets: Acne + Cancer (HAM10000)
===============================================================
"""

import pandas as pd
import os
import re
from pathlib import Path
from collections import Counter

# ─── Chemins ─────────────────────────────────────────────────
BASE        = Path(r"C:\Users\dell\Desktop\skin_agent\data")
ACNE_CSV    = BASE / "dataset acne" / "df.csv"
ACNE_IMGS   = BASE / "dataset acne" / "images"
CANCER_META = BASE / "dataset cancer" / "HAM10000_metadata.csv"
CANCER_IMG1 = BASE / "dataset cancer" / "HAM10000_images_part_1"
CANCER_IMG2 = BASE / "dataset cancer" / "HAM10000_images_part_2"
OUTPUT_DIR  = BASE / "cleaned"
OUTPUT_DIR.mkdir(exist_ok=True)

report_lines = []

def log(msg=""):
    print(msg)
    report_lines.append(msg)

# ================================================================
# 1. DATASET ACNE
# ================================================================
log("=" * 60)
log("  DATASET ACNE — df.csv")
log("=" * 60)

acne = pd.read_csv(ACNE_CSV)
log(f"\n[AVANT] Shape : {acne.shape}")
log(f"Colonnes : {acne.columns.tolist()}")
log(f"\nNull values :\n{acne.isnull().sum().to_string()}")
log(f"\nDuplicates : {acne.duplicated().sum()}")
log(f"\nAperçu :\n{acne.head(5).to_string()}")

# --- Renommer la colonne index sans nom ---
if acne.columns[0] in ['', 'Unnamed: 0']:
    acne = acne.rename(columns={acne.columns[0]: 'idx'})
    log("\n[FIX] Colonne index renommée en 'idx'")

# --- Supprimer doublons ---
n_dup = acne.duplicated().sum()
acne = acne.drop_duplicates().reset_index(drop=True)
log(f"[FIX] Doublons supprimés : {n_dup}")

# --- Supprimer les lignes avec valeurs nulles ---
n_null = acne.isnull().any(axis=1).sum()
acne = acne.dropna().reset_index(drop=True)
log(f"[FIX] Lignes nulles supprimées : {n_null}")

# --- Nettoyer la colonne 'files' : normaliser les chemins ---
if 'files' in acne.columns:
    acne['files'] = acne['files'].astype(str).str.strip()
    # Vérifier que le format est /dossier/fichier.jpg
    invalid_path = acne[~acne['files'].str.match(r'^/\d+/\d+\.(jpg|jpeg|png|bmp)$', case=False)]
    log(f"\n[CHECK] Chemins fichiers invalides : {len(invalid_path)}")
    if len(invalid_path) > 0:
        log(invalid_path.to_string())

# --- Vérifier l'existence réelle des images ---
def image_exists(path_str):
    # Le chemin relatif est style /dossier/fichier.jpg
    rel = path_str.lstrip('/')
    full = ACNE_IMGS / rel.replace('/', os.sep)
    return full.exists()

log("\n[CHECK] Vérification existence des images (sample 50)...")
sample_check = acne['files'].head(50).apply(image_exists)
log(f"Images trouvées (sur 50) : {sample_check.sum()}/50")

# Si toutes les 50 OK, on garde tout ; sinon on filtre
all_check = acne['files'].apply(image_exists)
n_missing_imgs = (~all_check).sum()
log(f"Images manquantes total : {n_missing_imgs}")
if n_missing_imgs > 0:
    acne = acne[all_check].reset_index(drop=True)
    log(f"[FIX] Lignes avec images manquantes supprimées : {n_missing_imgs}")

# --- Réinitialiser l'index proprement ---
acne = acne.reset_index(drop=True)

log(f"\n[APRÈS] Shape : {acne.shape}")

# --- Sauvegarder ---
acne_out = OUTPUT_DIR / "acne_cleaned.csv"
acne.to_csv(acne_out, index=False)
log(f"\n[SAVE] Acne nettoyé → {acne_out}")


# ================================================================
# 2. DATASET CANCER — HAM10000_metadata.csv
# ================================================================
log("\n" + "=" * 60)
log("  DATASET CANCER — HAM10000_metadata.csv")
log("=" * 60)

cancer = pd.read_csv(CANCER_META)
log(f"\n[AVANT] Shape : {cancer.shape}")
log(f"Colonnes : {cancer.columns.tolist()}")
log(f"\nNull values :\n{cancer.isnull().sum().to_string()}")
log(f"\nDuplicates (toutes colonnes) : {cancer.duplicated().sum()}")
log(f"\nDistribution 'dx' (diagnostic):\n{cancer['dx'].value_counts().to_string()}")
log(f"\nDistribution 'dx_type':\n{cancer['dx_type'].value_counts().to_string()}")
log(f"\nDistribution 'sex':\n{cancer['sex'].value_counts(dropna=False).to_string()}")
log(f"\nDistribution 'localization':\n{cancer['localization'].value_counts().to_string()}")
log(f"\nAge stats:\n{cancer['age'].describe().to_string()}")

# --- 2.1 Doublons stricts ---
n_dup = cancer.duplicated().sum()
cancer = cancer.drop_duplicates().reset_index(drop=True)
log(f"\n[FIX] Doublons stricts supprimés : {n_dup}")

# --- 2.2 Doublons d'image_id (même image, 2 entrées) ---
n_dup_img = cancer.duplicated(subset='image_id').sum()
log(f"[CHECK] Doublons image_id : {n_dup_img}")
# On garde la première occurrence
cancer = cancer.drop_duplicates(subset='image_id', keep='first').reset_index(drop=True)
log(f"[FIX] image_id dupliqués supprimés : {n_dup_img}")

# --- 2.3 Valeurs nulles ---
# 'age' peut avoir des NaN → imputation par la médiane par dx
if cancer['age'].isnull().sum() > 0:
    n_age_null = cancer['age'].isnull().sum()
    median_age_by_dx = cancer.groupby('dx')['age'].transform('median')
    cancer['age'] = cancer['age'].fillna(median_age_by_dx)
    # Si encore des NaN (groupe tout null), imputer par médiane globale
    cancer['age'] = cancer['age'].fillna(cancer['age'].median())
    log(f"[FIX] NaN 'age' imputés par médiane par 'dx' : {n_age_null}")

# 'sex' NaN → 'unknown'
if cancer['sex'].isnull().sum() > 0:
    n_sex_null = cancer['sex'].isnull().sum()
    cancer['sex'] = cancer['sex'].fillna('unknown')
    log(f"[FIX] NaN 'sex' remplacés par 'unknown' : {n_sex_null}")

# 'localization' NaN → 'unknown'
if cancer['localization'].isnull().sum() > 0:
    n_loc_null = cancer['localization'].isnull().sum()
    cancer['localization'] = cancer['localization'].fillna('unknown')
    log(f"[FIX] NaN 'localization' remplacés par 'unknown' : {n_loc_null}")

# --- 2.4 Normalisation des valeurs textuelles ---
cancer['sex'] = cancer['sex'].str.strip().str.lower()
cancer['dx'] = cancer['dx'].str.strip().str.lower()
cancer['dx_type'] = cancer['dx_type'].str.strip().str.lower()
cancer['localization'] = cancer['localization'].str.strip().str.lower()
log("[FIX] Normalisation texte (strip + lower) appliquée")

# --- 2.5 Âge : vérifier les valeurs aberrantes ---
age_outliers = cancer[(cancer['age'] < 0) | (cancer['age'] > 120)]
log(f"\n[CHECK] Âges aberrants (<0 ou >120) : {len(age_outliers)}")
if len(age_outliers) > 0:
    cancer = cancer[(cancer['age'] >= 0) & (cancer['age'] <= 120)].reset_index(drop=True)
    log(f"[FIX] Lignes âge aberrant supprimées : {len(age_outliers)}")

# --- 2.6 Vérifier cohérence image_id vs fichiers réels ---
def cancer_img_exists(image_id):
    fname = image_id + ".jpg"
    return (CANCER_IMG1 / fname).exists() or (CANCER_IMG2 / fname).exists()

log("\n[CHECK] Vérification existence images cancer (sample 50)...")
sample_ids = cancer['image_id'].head(50)
found = sample_ids.apply(cancer_img_exists).sum()
log(f"Images trouvées (sur 50) : {found}/50")

all_found = cancer['image_id'].apply(cancer_img_exists)
n_miss = (~all_found).sum()
log(f"Images manquantes total : {n_miss}")
if n_miss > 0:
    cancer = cancer[all_found].reset_index(drop=True)
    log(f"[FIX] Lignes avec images manquantes supprimées : {n_miss}")

# --- 2.7 Ajouter colonne image_path (chemin absolu) ---
def get_cancer_img_path(image_id):
    fname = image_id + ".jpg"
    p1 = CANCER_IMG1 / fname
    p2 = CANCER_IMG2 / fname
    if p1.exists():
        return str(p1)
    elif p2.exists():
        return str(p2)
    return None

cancer['image_path'] = cancer['image_id'].apply(get_cancer_img_path)
log(f"\n[ADD] Colonne 'image_path' ajoutée")

# --- 2.8 Résumé après nettoyage ---
log(f"\n[APRÈS] Shape : {cancer.shape}")
log(f"\nNull values restantes :\n{cancer.isnull().sum().to_string()}")
log(f"\nDistribution 'dx' finale:\n{cancer['dx'].value_counts().to_string()}")

# --- Sauvegarder ---
cancer_out = OUTPUT_DIR / "cancer_cleaned.csv"
cancer.to_csv(cancer_out, index=False)
log(f"\n[SAVE] Cancer nettoyé → {cancer_out}")


# ================================================================
# 3. RÉSUMÉ GLOBAL
# ================================================================
log("\n" + "=" * 60)
log("  RÉSUMÉ DU NETTOYAGE")
log("=" * 60)
log(f"\nDataset Acne    : {acne.shape[0]} lignes, {acne.shape[1]} colonnes")
log(f"Dataset Cancer  : {cancer.shape[0]} lignes, {cancer.shape[1]} colonnes")
log(f"\nFichiers sauvegardés dans : {OUTPUT_DIR}")
log(f"  - acne_cleaned.csv")
log(f"  - cancer_cleaned.csv")

# --- Écrire le rapport ---
report_path = OUTPUT_DIR / "rapport_nettoyage.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
log(f"\n[SAVE] Rapport → {report_path}")
log("\n✅ Nettoyage terminé avec succès !")
