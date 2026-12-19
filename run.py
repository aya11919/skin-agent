# ============================================================
#  SKIN AGENT — Script principal
#  Lance les étapes du pipeline dans l'ordre
#  Usage : py run.py [--step etape]
# ============================================================

import sys
import subprocess
from pathlib import Path

ROOT = Path(r"C:\Users\dell\Desktop\skin_agent")

STEPS = {
    "1_data_cleaning":  ROOT / "src" / "data" / "data_cleaning.py",
    "2_image_cleaning": ROOT / "src" / "data" / "image_cleaning.py",
    "3_eda":            ROOT / "src" / "eda.py",
    "4_preprocessing":  ROOT / "src" / "data" / "preprocessing.py",
    "5_train":          ROOT / "src" / "models" / "train.py",
    "6_evaluate":       ROOT / "src" / "models" / "evaluate.py",
}

def run_step(name, path):
    print(f"\n{'='*55}")
    print(f"  ▶ ÉTAPE : {name}")
    print(f"{'='*55}\n")
    result = subprocess.run([sys.executable, str(path)], check=False)
    if result.returncode != 0:
        print(f"\n❌ Erreur à l'étape {name} (code {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n✅ {name} — terminé")

if __name__ == "__main__":
    # Si un argument est passé, on lance seulement cette étape
    if len(sys.argv) >= 3 and sys.argv[1] == "--step":
        step = sys.argv[2]
        if step not in STEPS:
            print(f"❌ Étape inconnue : {step}")
            print(f"   Disponibles : {list(STEPS.keys())}")
            sys.exit(1)
        run_step(step, STEPS[step])
    else:
        # Sinon on lance tout le pipeline
        print("\n🚀 SKIN AGENT — Pipeline complet\n")
        for name, path in STEPS.items():
            run_step(name, path)
        print("\n🎉 Pipeline terminé avec succès !")
