"""
===============================================================
  SKIN AGENT - Étape 3 : EDA (Analyse Exploratoire des Données)
  Datasets: Acne + Cancer (HAM10000)
  Sorties : graphiques PNG dans outputs/eda/
===============================================================
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
import os
import random
from pathlib import Path

# ─── Chemins ───────────────────────────────────────────────
ROOT        = Path(r"C:\Users\dell\Desktop\skin_agent")
BASE        = ROOT / "data"
CLEANED     = BASE / "cleaned"
EDA_DIR     = ROOT / "outputs" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

ACNE_CSV    = CLEANED / "acne_cleaned.csv"
CANCER_CSV  = CLEANED / "cancer_cleaned.csv"
ACNE_IMGS   = BASE / "dataset acne" / "images"

# Style graphiques
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams['figure.dpi'] = 120

print("=" * 60)
print("  EDA — SKIN AGENT")
print("=" * 60)

# ================================================================
# 1. CHARGEMENT
# ================================================================
acne   = pd.read_csv(ACNE_CSV)
cancer = pd.read_csv(CANCER_CSV)

print(f"\n✅ Acne   chargé : {acne.shape[0]} lignes, {acne.shape[1]} colonnes")
print(f"✅ Cancer chargé : {cancer.shape[0]} lignes, {cancer.shape[1]} colonnes")

# ================================================================
# 2. ACNE — Aperçu
# ================================================================
print("\n" + "=" * 60)
print("  EDA — DATASET ACNE")
print("=" * 60)
print(acne.head(10).to_string())
print(f"\nColonnes : {acne.columns.tolist()}")
print(acne.describe(include='all').to_string())

# ── Extraire l'ID patient (dossier) et le numéro de prise (1, 2, 3) ──
acne['patient_id'] = acne['files'].str.extract(r'^/(\d+)/').astype(int)
acne['view_id']    = acne['files'].str.extract(r'/(\d+)\.\w+$').astype(int)

n_patients = acne['patient_id'].nunique()
imgs_per_patient = acne.groupby('patient_id').size()
print(f"\nNombre de patients : {n_patients}")
print(f"Images par patient : min={imgs_per_patient.min()}, max={imgs_per_patient.max()}, moyenne={imgs_per_patient.mean():.1f}")
print(f"Vues trouvées      :\n{acne['view_id'].value_counts().sort_index().to_string()}")

# Graphique : répartition des vues et images par patient
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
view_counts = acne['view_id'].value_counts().sort_index()
bars = axes[0].bar(view_counts.index.astype(str), view_counts.values, color=sns.color_palette("Set2", len(view_counts)))
axes[0].set_title("Images par angle/prise — Dataset Acne", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Prise (fichier)")
axes[0].set_ylabel("Nombre d'images")
for bar, val in zip(bars, view_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, str(val),
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

per_pat_counts = imgs_per_patient.value_counts().sort_index()
bars2 = axes[1].bar(per_pat_counts.index.astype(str), per_pat_counts.values, color="#66c2a5")
axes[1].set_title("Nombre d'images par patient", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Images par patient")
axes[1].set_ylabel("Nombre de patients")
for bar, val in zip(bars2, per_pat_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, str(val),
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
out = EDA_DIR / "acne_distribution.png"
plt.savefig(out)
plt.close()
print(f"\n[SAVE] {out}")

# Graphique : échantillon de 4 patients (3 vues chacun)
sample_patients = sorted(random.sample(acne['patient_id'].unique().tolist(), min(4, n_patients)))
fig, axes = plt.subplots(len(sample_patients), 3, figsize=(10, len(sample_patients) * 3))
fig.suptitle("Exemples d'images (4 patients × 3 vues) — Dataset Acne", fontsize=14, fontweight='bold')
for row, pid in enumerate(sample_patients):
    subset = sorted(acne[acne['patient_id'] == pid]['files'].tolist())[:3]
    for col in range(3):
        ax = axes[row][col] if len(sample_patients) > 1 else axes[col]
        if col < len(subset):
            rel = subset[col].lstrip('/')
            full_path = ACNE_IMGS / rel.replace('/', os.sep)
            try:
                img = mpimg.imread(str(full_path))
                ax.imshow(img)
            except Exception:
                ax.text(0.5, 0.5, 'Non trouvée', ha='center', va='center')
            ax.set_title(f"Patient {pid} — Vue {col+1}", fontsize=9)
        ax.axis('off')
plt.tight_layout()
out = EDA_DIR / "acne_sample_images.png"
plt.savefig(out)
plt.close()
print(f"[SAVE] {out}")

# ================================================================
# 3. CANCER — Aperçu
# ================================================================
print("\n" + "=" * 60)
print("  EDA — DATASET CANCER (HAM10000)")
print("=" * 60)
print(cancer.head(10).to_string())
print(f"\nColonnes : {cancer.columns.tolist()}")
print(cancer.describe(include='all').to_string())

# ── 3.1 Distribution des diagnostics (dx) ──
dx_labels = {
    'nv':    'Nævus mélanocytaire',
    'mel':   'Mélanome',
    'bkl':   'Kératose bénigne',
    'bcc':   'Carcinome basocellulaire',
    'akiec': 'Kératose actinique',
    'vasc':  'Lésion vasculaire',
    'df':    'Dermatofibrome',
}
cancer['dx_label'] = cancer['dx'].map(dx_labels).fillna(cancer['dx'])

dx_counts = cancer['dx'].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Barplot
colors = sns.color_palette("Set2", len(dx_counts))
bars = axes[0].barh(dx_counts.index[::-1], dx_counts.values[::-1], color=colors[::-1])
axes[0].set_title("Distribution des diagnostics (dx)", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Nombre d'images")
for bar, val in zip(bars, dx_counts.values[::-1]):
    axes[0].text(bar.get_width() + 30, bar.get_y() + bar.get_height()/2,
                 str(val), va='center', fontsize=10)

# Pie chart
axes[1].pie(dx_counts.values, labels=dx_counts.index, autopct='%1.1f%%',
            colors=colors, startangle=140)
axes[1].set_title("Répartition (%) des diagnostics", fontsize=13, fontweight='bold')

plt.tight_layout()
out = EDA_DIR / "cancer_dx_distribution.png"
plt.savefig(out)
plt.close()
print(f"\n[SAVE] {out}")

# ── 3.2 Distribution de l'âge par diagnostic ──
fig, ax = plt.subplots(figsize=(12, 6))
cancer.boxplot(column='age', by='dx', ax=ax,
               patch_artist=True,
               boxprops=dict(facecolor='lightblue', color='navy'),
               medianprops=dict(color='red', linewidth=2))
ax.set_title("Distribution de l'âge par diagnostic", fontsize=13, fontweight='bold')
ax.set_xlabel("Diagnostic (dx)")
ax.set_ylabel("Âge")
plt.suptitle("")
plt.tight_layout()
out = EDA_DIR / "cancer_age_by_dx.png"
plt.savefig(out)
plt.close()
print(f"[SAVE] {out}")

# ── 3.3 Distribution du sexe ──
fig, ax = plt.subplots(figsize=(7, 5))
sex_counts = cancer['sex'].value_counts()
ax.pie(sex_counts.values, labels=sex_counts.index, autopct='%1.1f%%',
       colors=['#66b3ff', '#ff9999', '#99ff99'], startangle=90)
ax.set_title("Répartition par sexe — Dataset Cancer", fontsize=13, fontweight='bold')
plt.tight_layout()
out = EDA_DIR / "cancer_sex_distribution.png"
plt.savefig(out)
plt.close()
print(f"[SAVE] {out}")

# ── 3.4 Localisation des lésions ──
fig, ax = plt.subplots(figsize=(10, 6))
loc_counts = cancer['localization'].value_counts()
sns.barplot(x=loc_counts.values, y=loc_counts.index, ax=ax, palette="Set2")
ax.set_title("Localisation des lésions — Dataset Cancer", fontsize=13, fontweight='bold')
ax.set_xlabel("Nombre de cas")
for i, val in enumerate(loc_counts.values):
    ax.text(val + 10, i, str(val), va='center', fontsize=9)
plt.tight_layout()
out = EDA_DIR / "cancer_localisation.png"
plt.savefig(out)
plt.close()
print(f"[SAVE] {out}")

# ── 3.5 Type de diagnostic (dx_type) ──
fig, ax = plt.subplots(figsize=(8, 5))
dxt_counts = cancer['dx_type'].value_counts()
ax.pie(dxt_counts.values, labels=dxt_counts.index, autopct='%1.1f%%',
       colors=sns.color_palette("pastel"), startangle=140)
ax.set_title("Méthode de diagnostic (dx_type)", fontsize=13, fontweight='bold')
plt.tight_layout()
out = EDA_DIR / "cancer_dx_type.png"
plt.savefig(out)
plt.close()
print(f"[SAVE] {out}")

# ── 3.6 Heatmap : Âge moyen par dx × localisation ──
pivot = cancer.pivot_table(values='age', index='localization', columns='dx', aggfunc='mean')
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax, linewidths=0.5)
ax.set_title("Âge moyen par localisation × diagnostic", fontsize=13, fontweight='bold')
plt.tight_layout()
out = EDA_DIR / "cancer_heatmap_age.png"
plt.savefig(out)
plt.close()
print(f"[SAVE] {out}")

# ── 3.7 Quelques images cancer par classe ──
cancer_classes = cancer['dx'].unique()
fig, axes = plt.subplots(len(cancer_classes), 3, figsize=(10, len(cancer_classes) * 3))
fig.suptitle("Exemples d'images par diagnostic — Dataset Cancer", fontsize=14, fontweight='bold')
for row, cls in enumerate(cancer_classes):
    subset = cancer[cancer['dx'] == cls]['image_path'].dropna().tolist()
    sample = random.sample(subset, min(3, len(subset)))
    for col, fpath in enumerate(sample):
        ax = axes[row][col]
        try:
            img = mpimg.imread(str(fpath))
            ax.imshow(img)
        except Exception:
            ax.text(0.5, 0.5, 'Non trouvée', ha='center', va='center')
        ax.set_title(f"{cls}", fontsize=9)
        ax.axis('off')
plt.tight_layout()
out = EDA_DIR / "cancer_sample_images.png"
plt.savefig(out)
plt.close()
print(f"[SAVE] {out}")

# ================================================================
# 4. RÉSUMÉ GLOBAL
# ================================================================
print("\n" + "=" * 60)
print("  RÉSUMÉ EDA")
print("=" * 60)
print(f"""
📊 DATASET ACNE
   - {acne.shape[0]} images
   - {n_patients} patients (3 vues par patient)

📊 DATASET CANCER
   - {cancer.shape[0]} images
   - {cancer['dx'].nunique()} classes de diagnostic : {cancer['dx'].unique().tolist()}
   - Âge moyen : {cancer['age'].mean():.1f} ans
   - Déséquilibre : nv={dx_counts['nv']} vs df={dx_counts['df']} (ratio {dx_counts['nv']//dx_counts['df']}:1)

📁 Graphiques sauvegardés dans : {EDA_DIR}
   - acne_distribution.png
   - acne_sample_images.png
   - cancer_dx_distribution.png
   - cancer_age_by_dx.png
   - cancer_sex_distribution.png
   - cancer_localisation.png
   - cancer_dx_type.png
   - cancer_heatmap_age.png
   - cancer_sample_images.png
""")
print("✅ EDA terminée avec succès !")
