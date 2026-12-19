# Segmentation cutanée (étape 2)

## Annoter les photos d'acné déjà présentes

Lancez l'outil depuis la racine du projet :

```powershell
python annotate_masks.py
```

Il parcourt les photos de `data/dataset acne/images` et ouvre par défaut celles
qui n'ont pas encore de masque. Peignez en rouge les boutons, enregistrez, puis
utilisez les flèches pour changer de photo. Le masque noir et blanc est
enregistré séparément dans `data/segmentation/masks`, avec le même sous-dossier
et nom de fichier que la photo. Les originaux ne sont pas modifiés. Pour corriger
des masques existants, lancez `python annotate_masks.py --include-annotated`.

Une fois plusieurs masques enregistrés, entraînez avec les photos existantes :

```powershell
python train.py --images "data/dataset acne/images" --masks data/segmentation/masks
```

Le modèle apprend uniquement sur les photos pour lesquelles un masque a été
enregistré.

Cette étape fournit un U-Net binaire PyTorch pour segmenter les pixels annotés
comme zones à problème. Le masque doit être dessiné et vérifié par une personne
qualifiée : le modèle ne pose pas de diagnostic.

## Données attendues

Placez les photos et leurs masques binaires dans les dossiers suivants. Les noms
de base doivent correspondre, même si les extensions diffèrent.

```text
data/segmentation/
├── images/
│   ├── photo_001.jpg
│   └── photo_002.jpg
└── masks/
    ├── photo_001.png
    └── photo_002.png
```

Dans chaque masque, les pixels noirs (0) sont l'arrière-plan et les pixels non
noirs sont les zones annotées. Les images sans masque exploitable ne peuvent pas
servir à entraîner une segmentation supervisée.

## Installer et entraîner

Depuis la racine du projet, installez les dépendances dans votre environnement
Python, puis lancez :

```powershell
python -m pip install -r requirements.txt
python train.py --images data/segmentation/images --masks data/segmentation/masks
```

Le script réserve une partie des paires pour la validation, entraîne avec Dice +
BCE, affiche l'IoU et sauvegarde le meilleur modèle dans
`models/unet_skin_best.pth`. Pour des photos multiples d'une même personne,
séparez les personnes entre entraînement et validation afin d'éviter une
évaluation trop optimiste.

## Afficher un masque sur une photo

Un U-Net d'acné pré-entraîné est fourni dans `models/`. Le script de test
l'utilise par défaut ; après un affinage, il choisit automatiquement le modèle
affiné. Il n'est donc pas nécessaire de lancer `train.py` pour une première
prédiction. Le checkpoint vient du dépôt public
`Merligus/acne-segmentation` et a été entraîné sur son jeu de données, pas sur
les photos personnelles de ce projet.

```powershell
python test_segmentation.py --image data/segmentation/images/photo_001.jpg
```

Une fenêtre compare la photo, le masque et la superposition rouge. La figure est
aussi enregistrée sous `outputs/segmentation_overlay.png`. Le seuil par défaut
de `has_problem` correspond à 1 % de la surface masquée.

Pour tester sur les photos d'acné déjà présentes dans le projet, par exemple :

```powershell
python test_segmentation.py --image "data/dataset acne/images/1/1.jpg"
```

L'entraînement affine par défaut le modèle pré-entraîné avec vos masques et crée
`models/unet_skin_finetuned_v2.pth`, le checkpoint chargé par le site. Le site
recharge aussi automatiquement les nouveaux poids après un réentraînement. Les photos de
validation sont maintenant séparées par dossier/personne pour éviter qu'une
même personne apparaisse dans les deux lots.

## Fonctions Python

Dans `src/segmentation.py`, `load_model(path)` charge le checkpoint,
`predict_mask(image)` produit un masque binaire à la résolution d'origine et
`has_problem(mask, seuil=0.01)` retourne `(présence, pourcentage_surface)`.

## Analyser une photo depuis le site

Depuis la racine du projet, démarrez l'application :

```powershell
python app_web.py
```

Ouvrez ensuite `http://127.0.0.1:8000`, choisissez **Analyser l'acné**, importez
une photo et cliquez **Analyser la photo**. Le site affiche le masque et les
zones estimées en rouge. Le serveur utilise le modèle affiné v2 s'il existe,
sinon le modèle affiné, puis le modèle pré-entraîné.

## Étape 5 : avis cosmétique avec Groq et Qwen

Installez les dépendances ajoutées :

```powershell
python -m pip install -r requirements.txt
```

Si le fichier `.env` n'existe pas, créez-le depuis le modèle :

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Dans `.env`, définissez `GROQ_API_KEY` avec votre clé secrète Groq et vérifiez
`GROQ_MODEL`. Ne partagez pas ce fichier. Le modèle par défaut est Qwen 3.8 27B.
L'offre gratuite Groq applique des quotas ; l'utilisation au-delà ou le passage
à l'offre développeur peut être payant.

Pour appeler les deux fonctions depuis Python :

```powershell
python -c "import pandas as pd; from src.llm import evaluate_product, recommend_products; print(evaluate_product(['Aqua', 'Glycerin', 'Niacinamide'], 'acné')); df = pd.read_csv('data/products.csv'); print(recommend_products('acné', df))"
```

Les fonctions renvoient des objets Python issus du JSON de Groq et lèvent
`LLMError` avec un message explicite si la clé, l'accès au modèle ou la réponse
JSON pose problème. Les résultats sont informatifs et ne remplacent pas l'avis
d'un dermatologue.

## Étape 6 : application web

L'interface à utiliser est le site web lancé avec `app_web.py`. Installez les
dépendances du projet, puis lancez :

```powershell
python -m pip install -r requirements.txt
python app_web.py
```

Ouvrez ensuite `http://127.0.0.1:8000`. La page permet d'analyser une photo,
de lire l'étiquette d'un produit ou d'afficher des recommandations du catalogue.

Les tests unitaires utilisent des fonctions simulées pour éviter de charger le
réseau Groq ou de lancer le modèle pendant les tests :

```powershell
python -m unittest discover -s tests -p test_workflow_pipeline.py -v
```
