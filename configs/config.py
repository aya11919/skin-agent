"""
===============================================================
  SKIN AGENT — Configuration globale du projet
  Modifiez ce fichier pour changer les chemins ou hyperparamètres
===============================================================
"""

from pathlib import Path

# ─── Racine du projet ──────────────────────────────────────
ROOT = Path(r"C:\Users\dell\Desktop\skin_agent")

# ─── Données brutes ────────────────────────────────────────
DATA_DIR        = ROOT / "data"
ACNE_CSV_RAW    = DATA_DIR / "dataset acne" / "df.csv"
ACNE_IMGS_DIR   = DATA_DIR / "dataset acne" / "images"
CANCER_META_RAW = DATA_DIR / "dataset cancer" / "HAM10000_metadata.csv"
CANCER_IMG1_DIR = DATA_DIR / "dataset cancer" / "HAM10000_images_part_1"
CANCER_IMG2_DIR = DATA_DIR / "dataset cancer" / "HAM10000_images_part_2"
SKINCARE_INGREDIENTS_CSV = DATA_DIR / "skincare_ingredients.csv"

# ─── Données nettoyées ─────────────────────────────────────
CLEANED_DIR  = DATA_DIR / "cleaned"
ACNE_CSV     = CLEANED_DIR / "acne_cleaned.csv"
CANCER_CSV   = CLEANED_DIR / "cancer_cleaned.csv"

# ─── Sorties ───────────────────────────────────────────────
OUTPUTS_DIR      = ROOT / "outputs"
EDA_DIR          = OUTPUTS_DIR / "eda"
CHECKPOINTS_DIR  = OUTPUTS_DIR / "checkpoints"
LOGS_DIR         = OUTPUTS_DIR / "logs"
PREDICTIONS_DIR  = OUTPUTS_DIR / "predictions"

# ─── Labels diagnostics cancer ────────────────────────────
CANCER_CLASSES = {
    'nv':    'Nævus mélanocytaire',
    'mel':   'Mélanome',
    'bkl':   'Kératose bénigne',
    'bcc':   'Carcinome basocellulaire',
    'akiec': 'Kératose actinique',
    'vasc':  'Lésion vasculaire',
    'df':    'Dermatofibrome',
}
CANCER_CLASS_NAMES = list(CANCER_CLASSES.keys())   # ['nv','mel',...]
NUM_CANCER_CLASSES = len(CANCER_CLASSES)            # 7

# ─── Labels sévérité acné ─────────────────────────────────
ACNE_SEVERITY_LABELS = {
    1: 'Légère',
    2: 'Modérée',
    3: 'Sévère',
}

# ─── Hyperparamètres modèle ────────────────────────────────
IMG_SIZE      = (224, 224)      # taille d'entrée (HxW)
BATCH_SIZE    = 32
NUM_EPOCHS    = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5
NUM_WORKERS   = 4               # workers DataLoader (0 sur Windows si problèmes)

# ─── Train / Val / Test split ─────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ─── Modèle backbone ──────────────────────────────────────
BACKBONE      = "efficientnet_b0"   # ou 'resnet50', 'mobilenet_v3_small'
PRETRAINED    = True
FREEZE_BASE   = False               # True = fine-tuning uniquement la tête

# ─── Device ───────────────────────────────────────────────
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

if __name__ == "__main__":
    print("=" * 55)
    print("  SKIN AGENT — Configuration")
    print("=" * 55)
    print(f"  ROOT        : {ROOT}")
    print(f"  DEVICE      : {DEVICE}")
    print(f"  IMG_SIZE    : {IMG_SIZE}")
    print(f"  BATCH_SIZE  : {BATCH_SIZE}")
    print(f"  NUM_EPOCHS  : {NUM_EPOCHS}")
    print(f"  BACKBONE    : {BACKBONE}")
    print(f"  CANCER CLS  : {NUM_CANCER_CLASSES} classes")
    print("=" * 55)
