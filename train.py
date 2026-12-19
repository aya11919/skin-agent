"""Entraîne un U-Net sur des paires d'images et de masques binaires."""

import argparse
import random
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF

SIZE = 256
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resize_and_pad(image: Image.Image, mode: str) -> Image.Image:
    """Redimensionne sans déformer et centre l'image sur un carré noir."""
    width, height = image.size
    factor = min(SIZE / width, SIZE / height)
    new_size = (max(1, round(width * factor)), max(1, round(height * factor)))
    interpolation = Image.Resampling.NEAREST if mode == "L" else Image.Resampling.BILINEAR
    resized = image.resize(new_size, interpolation)
    canvas = Image.new(mode, (SIZE, SIZE), 0)
    canvas.paste(resized, ((SIZE - new_size[0]) // 2, (SIZE - new_size[1]) // 2))
    return canvas


class SkinMaskDataset(Dataset):
    """Lit des paires dans des dossiers imbriqués avec chemins relatifs identiques."""

    def __init__(self, images_dir: Path, masks_dir: Path):
        images_dir = images_dir.resolve()
        masks_dir = masks_dir.resolve()
        self.pairs = []
        for image in sorted(images_dir.rglob("*")):
            if image.is_file() and image.suffix.lower() in EXTENSIONS:
                mask = masks_dir / image.relative_to(images_dir).with_suffix(".png")
                if mask.is_file():
                    self.pairs.append((image, mask))
        if not self.pairs:
            raise ValueError(
                f"Aucune paire trouvée. Vérifiez {images_dir} et {masks_dir} "
                "(même chemin relatif et même nom, masque PNG)."
            )
        # Empêche un entraînement inutile si les masques ont tous été enregistrés vides.
        non_empty = []
        for _image_path, mask_path in self.pairs:
            with Image.open(mask_path) as mask_image:
                if mask_image.convert("L").getbbox() is not None:
                    non_empty.append(mask_path)
        if not non_empty:
            raise ValueError(
                f"Les {len(self.pairs)} masques trouvés sont tous noirs (vides). "
                "Ouvrez annotate_masks.py, peignez les boutons en blanc/rouge et "
                "enregistrez les masques avant de relancer l'entraînement."
            )
        print(f"Paires utilisables : {len(self.pairs)} ; masques avec zones annotées : {len(non_empty)}")
        self.images_dir = images_dir.resolve()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as im:
            image = resize_and_pad(im.convert("RGB"), "RGB")
        with Image.open(mask_path) as im:
            mask = resize_and_pad(im.convert("L"), "L")
        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(
            image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        mask_tensor = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32)).unsqueeze(0)
        return image_tensor, mask_tensor


def split_by_person(dataset: SkinMaskDataset, val_fraction: float, seed: int):
    """Sépare les personnes entières afin d'éviter les photos d'une même personne
    dans l'entraînement et dans la validation.
    """
    groups = {}
    for index, (image_path, _mask_path) in enumerate(dataset.pairs):
        relative = image_path.relative_to(dataset.images_dir)
        # Les jeux rangés en dossiers utilisent un dossier = personne. Pour un
        # dossier plat, chaque image est considérée comme une personne différente.
        group_name = str(relative.parent) if str(relative.parent) != "." else image_path.stem
        groups.setdefault(group_name, []).append(index)
    if len(groups) < 2:
        raise ValueError(
            "Il faut au moins deux dossiers/personnes annotés pour créer une "
            "validation séparée sans mélanger les photos d'une même personne."
        )

    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    target_val_count = max(1, round(len(dataset) * val_fraction))
    val_groups = []
    val_count = 0
    for group_name in shuffled:
        if len(val_groups) >= len(shuffled) - 1:
            break  # Garde toujours au moins une personne pour l'entraînement.
        if val_count < target_val_count or not val_groups:
            val_groups.append(group_name)
            val_count += len(groups[group_name])

    val_indices = [i for name in val_groups for i in groups[name]]
    train_indices = [
        i for name, indices in groups.items() if name not in val_groups for i in indices
    ]
    print(
        f"Séparation par personne : {len(train_indices)} photos / "
        f"{len(groups) - len(val_groups)} personnes pour l'entraînement ; "
        f"{len(val_indices)} photos / {len(val_groups)} personnes pour la validation."
    )
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def dice_bce_loss(logits, targets, bce_loss, dice_loss):
    """Combine la perte Dice et la binary cross-entropy."""
    return bce_loss(logits, targets) + dice_loss(logits, targets)


def iou_score(logits, targets):
    """Calcule l'IoU binaire agrégé sur les pixels du lot."""
    predictions = torch.sigmoid(logits) >= 0.5
    targets = targets >= 0.5
    intersection = (predictions & targets).sum().float()
    union = (predictions | targets).sum().float()
    return float((intersection / union.clamp_min(1)).item())


def run_epoch(model, loader, optimizer, device, bce_loss, dice_loss, training):
    """Exécute un passage d'entraînement ou de validation."""
    model.train(training)
    total_loss = total_iou = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = dice_bce_loss(logits, masks, bce_loss, dice_loss)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item())
            total_iou += iou_score(logits.detach(), masks)
    return total_loss / len(loader), total_iou / len(loader)


def main():
    """Prépare les lots, entraîne le U-Net et sauvegarde le meilleur IoU val."""
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--images", type=Path, default=root / "data/segmentation/images")
    parser.add_argument("--masks", type=Path, default=root / "data/segmentation/masks")
    parser.add_argument("--output", type=Path, default=root / "models/unet_skin_finetuned_v2.pth")
    parser.add_argument(
        "--init-checkpoint", type=Path,
        default=root / "models/pretrained_acne_unet_mobilenet_v2.pth",
        help="Poids U-Net d'acné de départ (par défaut, modèle pré-entraîné fourni).",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Taux d'apprentissage (plus faible pour un affinage prudent).")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--positive-weight", type=float, default=30.0,
                        help="Poids des pixels boutons (utile car ils sont peu nombreux).")
    parser.add_argument("--encoder", default=None,
                        help="À laisser vide pour détecter l'encodeur du checkpoint.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction doit être compris entre 0 et 1.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SkinMaskDataset(args.images, args.masks)
    if len(dataset) < 30:
        print(
            f"Attention : seulement {len(dataset)} paires sont disponibles. "
            "Le modèle est encore expérimental ; annotez davantage de photos pour l'évaluer."
        )
    train_set, val_set = split_by_person(dataset, args.val_fraction, args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    if not args.init_checkpoint.is_file():
        raise FileNotFoundError(f"Poids de départ introuvables : {args.init_checkpoint}")
    initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    if isinstance(initial, dict) and "model_state_dict" in initial:
        initial_weights = initial["model_state_dict"]
        initial_encoder = initial.get("encoder_name", "resnet34")
    else:
        initial_weights = initial
        initial_encoder = (
            "mobilenet_v2" if any(key.startswith("encoder.features.") for key in initial_weights)
            else "resnet34"
        )
    encoder_name = args.encoder or initial_encoder
    model = smp.Unet(
        encoder_name=encoder_name, encoder_weights=None,
        in_channels=3, classes=1, activation=None,
    ).to(device)
    model.load_state_dict(initial_weights)
    print(f"Affinage à partir du modèle pré-entraîné : {args.init_checkpoint}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Les boutons occupent peu de pixels ; les pondérer évite que le modèle
    # apprenne simplement à prédire l'arrière-plan partout.
    bce_loss = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(args.positive_weight, device=device)
    )
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
    best_iou = -1.0
    best_val_loss = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_iou = run_epoch(
            model, train_loader, optimizer, device, bce_loss, dice_loss, True
        )
        val_loss, val_iou = run_epoch(
            model, val_loader, optimizer, device, bce_loss, dice_loss, False
        )
        print(
            f"Époque {epoch}/{args.epochs} | "
            f"train loss={train_loss:.4f} IoU={train_iou:.4f} | "
            f"val loss={val_loss:.4f} IoU={val_iou:.4f}"
        )
        # Quand plusieurs époques ont un IoU nul, garder la moins mauvaise
        # selon la perte de validation plutôt que le checkpoint aléatoire d'époque 1.
        if val_iou > best_iou or (val_iou == best_iou and val_loss < best_val_loss):
            best_iou = val_iou
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "encoder_name": encoder_name,
                "image_size": SIZE,
                "threshold": 0.5,
                "preprocessing": "letterbox",
                "val_iou": best_iou,
            }, args.output)
            print(f"Meilleur modèle sauvegardé : {args.output}")


if __name__ == "__main__":
    main()
