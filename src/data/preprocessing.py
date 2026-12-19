"""
===============================================================
  SKIN AGENT - Étape 4 : Preprocessing & Split Train / Val / Test
  - Découpage HAM10000 par lesion_id (zéro fuite entre sous-ensembles)
  - Stratification par diagnostic (dx)
  - Calcul des poids de classes sur le jeu d'entraînement
  - Découpage Acne par patient_id (zéro fuite)
  - Sauvegarde des CSV + rapport de preuve
===============================================================
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(r"C:\Users\dell\Desktop\skin_agent")
sys.path.insert(0, str(ROOT))

from configs.config import (
    ACNE_CSV,
    CANCER_CLASS_NAMES,
    CANCER_CSV,
    CLEANED_DIR,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

report_lines = []


def log(msg: str = "") -> None:
    print(msg)
    report_lines.append(msg)


def split_cancer_by_lesion(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe HAM10000 par lesion_id avec stratification sur dx."""
    lesions = df.groupby("lesion_id")["dx"].first().reset_index()

    val_test_ratio = VAL_RATIO + TEST_RATIO
    train_lesions, temp_lesions = train_test_split(
        lesions,
        test_size=val_test_ratio,
        stratify=lesions["dx"],
        random_state=RANDOM_SEED,
    )

    relative_test = TEST_RATIO / val_test_ratio
    val_lesions, test_lesions = train_test_split(
        temp_lesions,
        test_size=relative_test,
        stratify=temp_lesions["dx"],
        random_state=RANDOM_SEED,
    )

    train_ids = set(train_lesions["lesion_id"])
    val_ids = set(val_lesions["lesion_id"])
    test_ids = set(test_lesions["lesion_id"])

    # Vérification stricte : aucune fuite de lesion_id
    assert len(train_ids & val_ids) == 0, "Fuite lesion_id entre train et val !"
    assert len(train_ids & test_ids) == 0, "Fuite lesion_id entre train et test !"
    assert len(val_ids & test_ids) == 0, "Fuite lesion_id entre val et test !"

    train_df = df[df["lesion_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["lesion_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["lesion_id"].isin(test_ids)].reset_index(drop=True)

    # Ajouter l'indice numérique de classe
    label_to_idx = {name: i for i, name in enumerate(CANCER_CLASS_NAMES)}
    for split_df in (train_df, val_df, test_df):
        split_df["label"] = split_df["dx"].map(label_to_idx)

    return train_df, val_df, test_df


def split_acne_by_patient(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe le dataset Acné par patient_id (sans fuite entre vues d'un même patient)."""
    df = df.copy()
    df["patient_id"] = df["files"].str.extract(r"^/(\d+)/").astype(int)
    df["view_id"] = df["files"].str.extract(r"/(\d+)\.\w+$").astype(int)

    patients = df["patient_id"].unique()
    val_test_ratio = VAL_RATIO + TEST_RATIO
    train_p, temp_p = train_test_split(patients, test_size=val_test_ratio, random_state=RANDOM_SEED)
    val_p, test_p = train_test_split(
        temp_p, test_size=TEST_RATIO / val_test_ratio, random_state=RANDOM_SEED
    )

    train_set, val_set, test_set = set(train_p), set(val_p), set(test_p)
    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0

    return (
        df[df["patient_id"].isin(train_set)].reset_index(drop=True),
        df[df["patient_id"].isin(val_set)].reset_index(drop=True),
        df[df["patient_id"].isin(test_set)].reset_index(drop=True),
    )


def main() -> None:
    log("=" * 60)
    log("  PREPROCESSING & SPLIT — SKIN AGENT")
    log("=" * 60)

    # ── 1. CANCER (HAM10000) ─────────────────────────────────
    cancer = pd.read_csv(CANCER_CSV)
    train_c, val_c, test_c = split_cancer_by_lesion(cancer)

    log(f"\n📊 HAM10000 — Total : {len(cancer)} images ({cancer['lesion_id'].nunique()} lésions)")
    log(f"   Train : {len(train_c)} images ({train_c['lesion_id'].nunique()} lésions)")
    log(f"   Val   : {len(val_c)} images ({val_c['lesion_id'].nunique()} lésions)")
    log(f"   Test  : {len(test_c)} images ({test_c['lesion_id'].nunique()} lésions)")
    log("   ✅ Vérification zéro fuite lesion_id : OK")

    # Distribution par classe
    dist = pd.DataFrame({
        "train": train_c["dx"].value_counts(),
        "val": val_c["dx"].value_counts(),
        "test": test_c["dx"].value_counts(),
    }).reindex(CANCER_CLASS_NAMES).fillna(0).astype(int)
    log(f"\nDistribution par classe :\n{dist.to_string()}")

    # Poids de classes calculés uniquement sur TRAIN
    y_train = train_c["label"].values
    classes = np.arange(len(CANCER_CLASS_NAMES))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {
        CANCER_CLASS_NAMES[i]: round(float(w), 4) for i, w in enumerate(weights)
    }
    log("\n⚖️ Poids de classes (balanced, calculés sur train) :")
    for cls, w in class_weights.items():
        log(f"   {cls:6s} : {w:.4f}")

    # Sauvegardes Cancer
    train_c.to_csv(CLEANED_DIR / "cancer_train.csv", index=False)
    val_c.to_csv(CLEANED_DIR / "cancer_val.csv", index=False)
    test_c.to_csv(CLEANED_DIR / "cancer_test.csv", index=False)
    with open(CLEANED_DIR / "cancer_class_weights.json", "w", encoding="utf-8") as f:
        json.dump(class_weights, f, indent=2, ensure_ascii=False)

    # ── 2. ACNE ──────────────────────────────────────────────
    acne = pd.read_csv(ACNE_CSV)
    train_a, val_a, test_a = split_acne_by_patient(acne)

    log(f"\n📊 ACNE — Total : {len(acne)} images ({train_a['patient_id'].nunique() + val_a['patient_id'].nunique() + test_a['patient_id'].nunique()} patients)")
    log(f"   Train : {len(train_a)} images ({train_a['patient_id'].nunique()} patients)")
    log(f"   Val   : {len(val_a)} images ({val_a['patient_id'].nunique()} patients)")
    log(f"   Test  : {len(test_a)} images ({test_a['patient_id'].nunique()} patients)")
    log("   ✅ Vérification zéro fuite patient_id : OK")

    train_a.to_csv(CLEANED_DIR / "acne_train.csv", index=False)
    val_a.to_csv(CLEANED_DIR / "acne_val.csv", index=False)
    test_a.to_csv(CLEANED_DIR / "acne_test.csv", index=False)

    # ── 3. Rapport ───────────────────────────────────────────
    report_path = CLEANED_DIR / "rapport_preprocessing.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    log(f"\n[SAVE] Fichiers sauvegardés dans : {CLEANED_DIR}")
    log(f"[SAVE] Rapport → {report_path}")
    log("\n✅ Preprocessing terminé avec succès !")


if __name__ == "__main__":
    main()
