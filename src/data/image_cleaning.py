"""
===============================================================
  SKIN AGENT - Nettoyage des IMAGES
  Datasets: Acne + Cancer (HAM10000)
  Actions:
    - Détection images corrompues (illisibles)
    - Détection doublons (hash MD5)
    - Détection images trop petites (<32x32)
    - Mise à jour des CSV nettoyés
    - Rapport complet
===============================================================
"""

import os
import hashlib
import csv
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import pandas as pd
import shutil

# ─── Chemins ─────────────────────────────────────────────────
BASE        = Path(r"C:\Users\dell\Desktop\skin_agent\data")
ACNE_IMGS   = BASE / "dataset acne" / "images"
CANCER_IMG1 = BASE / "dataset cancer" / "HAM10000_images_part_1"
CANCER_IMG2 = BASE / "dataset cancer" / "HAM10000_images_part_2"
CLEANED_DIR = BASE / "cleaned"
ACNE_CSV    = CLEANED_DIR / "acne_cleaned.csv"
CANCER_CSV  = CLEANED_DIR / "cancer_cleaned.csv"

MIN_SIZE    = 32   # px — taille minimale acceptable

report_lines = []

def log(msg=""):
    print(msg)
    report_lines.append(msg)

# ─── Utilitaires ─────────────────────────────────────────────

def md5_hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def check_image(path: Path):
    """
    Retourne un dict avec les infos de l'image.
    is_valid=False si corrompue ou trop petite.
    """
    result = {
        'path': path,
        'is_valid': True,
        'reason': None,
        'width': None,
        'height': None,
        'mode': None,
        'hash': None,
    }
    try:
        with Image.open(path) as img:
            img.verify()          # détecte la corruption
        # Recharger après verify() (verify ferme le fichier)
        with Image.open(path) as img:
            img.load()            # force le décodage complet
            result['width']  = img.width
            result['height'] = img.height
            result['mode']   = img.mode
        if result['width'] < MIN_SIZE or result['height'] < MIN_SIZE:
            result['is_valid'] = False
            result['reason']   = f"Trop petite ({result['width']}x{result['height']})"
        result['hash'] = md5_hash(path)
    except (UnidentifiedImageError, Exception) as e:
        result['is_valid'] = False
        result['reason']   = f"Corrompue: {e}"
    return result

def scan_folder(folder: Path, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
    """Retourne tous les fichiers image dans le dossier (récursif)."""
    files = []
    for ext in extensions:
        files.extend(folder.rglob(f'*{ext}'))
        files.extend(folder.rglob(f'*{ext.upper()}'))
    return sorted(set(files))

def scan_and_report(label, img_paths):
    """Analyse une liste d'images, retourne stats + listes problèmes."""
    log(f"\n📂 Scan {label} — {len(img_paths)} images à analyser...")

    corrupted  = []
    too_small  = []
    hashes     = {}   # hash → premier fichier
    duplicates = []   # (chemin, doublon_de)
    valid_paths = []

    for i, p in enumerate(img_paths):
        if i % 500 == 0 and i > 0:
            log(f"   ... {i}/{len(img_paths)} traités")
        info = check_image(p)
        if not info['is_valid']:
            if info['reason'] and 'petite' in info['reason']:
                too_small.append((p, info['reason']))
            else:
                corrupted.append((p, info['reason']))
        else:
            h = info['hash']
            if h in hashes:
                duplicates.append((p, hashes[h]))
            else:
                hashes[h] = p
                valid_paths.append(p)

    log(f"\n   ✅ Images valides     : {len(valid_paths)}")
    log(f"   ❌ Corrompues         : {len(corrupted)}")
    log(f"   ⚠️  Trop petites       : {len(too_small)}")
    log(f"   🔁 Doublons           : {len(duplicates)}")

    if corrupted:
        log(f"\n   Corrompues :")
        for p, r in corrupted[:20]:
            log(f"     - {p.name} → {r}")
        if len(corrupted) > 20:
            log(f"     ... et {len(corrupted)-20} autres")

    if too_small:
        log(f"\n   Trop petites :")
        for p, r in too_small[:20]:
            log(f"     - {p.name} → {r}")

    if duplicates:
        log(f"\n   Doublons (image = copie de) :")
        for p, orig in duplicates[:20]:
            log(f"     - {p.name}  ≡  {orig.name}")
        if len(duplicates) > 20:
            log(f"     ... et {len(duplicates)-20} autres")

    return {
        'valid': valid_paths,
        'corrupted': corrupted,
        'too_small': too_small,
        'duplicates': duplicates,
    }


# ================================================================
# 1. ACNE — Scan de toutes les images
# ================================================================
log("=" * 60)
log("  NETTOYAGE IMAGES — DATASET ACNE")
log("=" * 60)

acne_imgs = scan_folder(ACNE_IMGS)
acne_stats = scan_and_report("Acne", acne_imgs)

# Construire l'ensemble des chemins à EXCLURE du CSV
acne_bad_paths = set()
for p, _ in acne_stats['corrupted']:
    acne_bad_paths.add(p)
for p, _ in acne_stats['too_small']:
    acne_bad_paths.add(p)
for p, _ in acne_stats['duplicates']:
    acne_bad_paths.add(p)   # on exclut la copie, on garde l'original

# Mettre à jour le CSV Acne
acne_df = pd.read_csv(ACNE_CSV)
before_acne = len(acne_df)

def acne_img_full(rel_path):
    """Convertit /dossier/fichier.jpg → chemin absolu."""
    return ACNE_IMGS / rel_path.lstrip('/').replace('/', os.sep)

if acne_bad_paths:
    mask = acne_df['files'].apply(lambda r: acne_img_full(r) not in acne_bad_paths)
    acne_df = acne_df[mask].reset_index(drop=True)
    removed = before_acne - len(acne_df)
    log(f"\n[FIX CSV] Acne : {removed} lignes supprimées du CSV")
else:
    log(f"\n[OK] Aucune image problématique — CSV Acne inchangé")

acne_df.to_csv(ACNE_CSV, index=False)
log(f"[SAVE] {ACNE_CSV} mis à jour ({len(acne_df)} lignes)")


# ================================================================
# 2. CANCER — Scan des deux dossiers d'images
# ================================================================
log("\n" + "=" * 60)
log("  NETTOYAGE IMAGES — DATASET CANCER (HAM10000)")
log("=" * 60)

cancer_imgs = scan_folder(CANCER_IMG1) + scan_folder(CANCER_IMG2)
cancer_stats = scan_and_report("Cancer", cancer_imgs)

# Construire l'ensemble des image_id à EXCLURE
cancer_bad_ids = set()
for p, _ in cancer_stats['corrupted']:
    cancer_bad_ids.add(p.stem)   # ex: ISIC_0027419
for p, _ in cancer_stats['too_small']:
    cancer_bad_ids.add(p.stem)
for p, _ in cancer_stats['duplicates']:
    cancer_bad_ids.add(p.stem)

# Mettre à jour le CSV Cancer
cancer_df = pd.read_csv(CANCER_CSV)
before_cancer = len(cancer_df)

if cancer_bad_ids:
    cancer_df = cancer_df[~cancer_df['image_id'].isin(cancer_bad_ids)].reset_index(drop=True)
    removed = before_cancer - len(cancer_df)
    log(f"\n[FIX CSV] Cancer : {removed} lignes supprimées du CSV")
else:
    log(f"\n[OK] Aucune image problématique — CSV Cancer inchangé")

cancer_df.to_csv(CANCER_CSV, index=False)
log(f"[SAVE] {CANCER_CSV} mis à jour ({len(cancer_df)} lignes)")


# ================================================================
# 3. RÉSUMÉ GLOBAL
# ================================================================
log("\n" + "=" * 60)
log("  RÉSUMÉ NETTOYAGE IMAGES")
log("=" * 60)

total_acne   = len(acne_imgs)
total_cancer = len(cancer_imgs)

log(f"""
╔══════════════════════════════════════════════════════╗
║          DATASET ACNE ({total_acne} images)
╠══════════════════════════════════════════════════════╣
║  ✅ Valides              : {len(acne_stats['valid'])}
║  ❌ Corrompues           : {len(acne_stats['corrupted'])}
║  ⚠️  Trop petites (<32px) : {len(acne_stats['too_small'])}
║  🔁 Doublons             : {len(acne_stats['duplicates'])}
╠══════════════════════════════════════════════════════╣
║          DATASET CANCER ({total_cancer} images)
╠══════════════════════════════════════════════════════╣
║  ✅ Valides              : {len(cancer_stats['valid'])}
║  ❌ Corrompues           : {len(cancer_stats['corrupted'])}
║  ⚠️  Trop petites (<32px) : {len(cancer_stats['too_small'])}
║  🔁 Doublons             : {len(cancer_stats['duplicates'])}
╚══════════════════════════════════════════════════════╝
""")

# Rapport final
report_path = CLEANED_DIR / "rapport_nettoyage_images.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
log(f"[SAVE] Rapport images → {report_path}")
log("\n✅ Nettoyage des images terminé !")
