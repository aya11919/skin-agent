"""Petit outil Tkinter pour annoter les boutons sur les photos existantes."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class MaskAnnotator:
    """Affiche chaque photo, peint les boutons et sauvegarde un masque séparé."""

    def __init__(self, root: tk.Tk, images_dir: Path, masks_dir: Path,
                 include_annotated: bool = False):
        self.root = root
        self.images_dir = images_dir.resolve()
        self.masks_dir = masks_dir.resolve()
        all_files = sorted(
            (path for path in self.images_dir.rglob("*")
             if path.is_file() and path.suffix.lower() in EXTENSIONS),
            key=lambda path: str(path).lower(),
        )
        if not all_files:
            raise FileNotFoundError(f"Aucune photo trouvée dans {self.images_dir}")
        self.total_images = len(all_files)
        self.already_annotated = sum(self.mask_path(path).is_file() for path in all_files)
        self.files = all_files if include_annotated else [
            path for path in all_files if not self.mask_path(path).is_file()
        ]
        if not self.files:
            raise FileNotFoundError(
                f"Toutes les {self.total_images} photos ont déjà un masque. "
                "Pour corriger des masques existants, relancez avec --include-annotated."
            )

        self.index = 0
        self.brush_size = tk.IntVar(value=18)
        self.erase_mode = False
        self.mask = None
        self.original = None
        self.scale = 1.0
        self.offset_x = self.offset_y = 0
        self.last_point = None
        self.stroke_before = None
        self.dirty = False
        self.photo_ref = None

        root.title("Annotation des boutons d'acné — Skin Agent")
        root.geometry("1180x850")
        root.minsize(900, 650)
        self._build_ui()
        self.load_image()

    def _build_ui(self):
        """Construit les commandes principales et la zone d'image."""
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="← Photo précédente", command=self.previous).pack(side="left")
        ttk.Button(top, text="Photo suivante →", command=self.next).pack(side="left", padx=6)
        ttk.Button(top, text="Enregistrer le masque", command=self.save).pack(side="left", padx=6)
        ttk.Button(top, text="Annuler le trait", command=self.undo).pack(side="left", padx=6)

        tools = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        tools.pack(fill="x")
        self.mode_button = ttk.Button(tools, text="Mode : peindre", command=self.toggle_eraser)
        self.mode_button.pack(side="left")
        ttk.Button(tools, text="Effacer tout le masque", command=self.clear).pack(side="left", padx=8)
        ttk.Label(tools, text="Taille du pinceau :").pack(side="left", padx=(16, 4))
        ttk.Scale(tools, from_=4, to=80, variable=self.brush_size, orient="horizontal", length=180).pack(side="left")
        ttk.Label(tools, text="Peins en rouge les boutons, puis enregistre. Noir = fond ; blanc = bouton.").pack(side="right")

        self.info = ttk.Label(self.root, padding=(10, 2))
        self.info.pack(fill="x")
        self.canvas = tk.Canvas(self.root, background="#202a2a", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        self.canvas.bind("<ButtonPress-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.continue_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)
        self.canvas.bind("<Configure>", lambda _event: self.render())

    def mask_path(self, image_path: Path) -> Path:
        """Conserve les sous-dossiers et le nom, avec un masque PNG séparé."""
        relative = image_path.relative_to(self.images_dir).with_suffix(".png")
        return self.masks_dir / relative

    def load_image(self):
        """Charge la photo courante et son masque sauvegardé, s'il existe."""
        path = self.files[self.index]
        with Image.open(path) as image:
            self.original = image.convert("RGB")
        saved = self.mask_path(path)
        if saved.is_file():
            with Image.open(saved) as image:
                self.mask = image.convert("L").resize(self.original.size, Image.Resampling.NEAREST)
        else:
            self.mask = Image.new("L", self.original.size, 0)
        self.dirty = False
        self.info.config(
            text=f"Photo {self.index + 1}/{len(self.files)} : "
                 f"{path.relative_to(self.images_dir)}   |   "
                 f"Nouvelles photos à annoter : {len(self.files)}   |   "
                 f"Masque : {saved.relative_to(self.masks_dir)}"
        )
        self.render()

    def render(self):
        """Rafraîchit la photo avec une superposition rouge sur les zones peintes."""
        if self.original is None or not self.canvas.winfo_exists():
            return
        width, height = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        self.scale = min(width / self.original.width, height / self.original.height)
        display_size = (max(1, round(self.original.width * self.scale)),
                        max(1, round(self.original.height * self.scale)))
        self.offset_x = (width - display_size[0]) // 2
        self.offset_y = (height - display_size[1]) // 2
        base = self.original.resize(display_size, Image.Resampling.LANCZOS).convert("RGBA")
        mask = self.mask.resize(display_size, Image.Resampling.NEAREST)
        red_layer = Image.new("RGBA", display_size, (255, 45, 70, 0))
        red_layer.putalpha(mask.point(lambda value: round(value * 0.48)))
        base.alpha_composite(red_layer)
        self.photo_ref = ImageTk.PhotoImage(base)
        self.canvas.delete("all")
        self.canvas.create_image(self.offset_x, self.offset_y, image=self.photo_ref, anchor="nw")

    def canvas_to_image(self, x, y):
        """Convertit les coordonnées du clic vers les pixels originaux."""
        image_x = (x - self.offset_x) / self.scale
        image_y = (y - self.offset_y) / self.scale
        if not (0 <= image_x < self.original.width and 0 <= image_y < self.original.height):
            return None
        return round(image_x), round(image_y)

    def start_stroke(self, event):
        """Commence un trait et garde une copie pour la fonction annuler."""
        point = self.canvas_to_image(event.x, event.y)
        if point is None:
            return
        self.stroke_before = self.mask.copy()
        self.last_point = point
        self.paint_line(point, point)
        self.render()

    def continue_stroke(self, event):
        """Ajoute un segment au trait en cours."""
        point = self.canvas_to_image(event.x, event.y)
        if point is None or self.last_point is None:
            return
        self.paint_line(self.last_point, point)
        self.last_point = point
        self.render()

    def paint_line(self, start, end):
        """Peint un segment blanc ou l'efface en noir sur le masque binaire."""
        painter = ImageDraw.Draw(self.mask)
        radius = max(2, int(self.brush_size.get() / self.scale))
        color = 0 if self.erase_mode else 255
        painter.line([start, end], fill=color, width=radius)
        x, y = end
        painter.ellipse((x - radius // 2, y - radius // 2,
                         x + radius // 2, y + radius // 2), fill=color)
        self.dirty = True

    def end_stroke(self, _event):
        """Termine le trait courant."""
        self.last_point = None

    def undo(self):
        """Restaure le masque d'avant le dernier trait."""
        if self.stroke_before is not None:
            self.mask = self.stroke_before.copy()
            self.stroke_before = None
            self.dirty = True
            self.render()

    def toggle_eraser(self):
        """Bascule entre peinture des boutons et gomme."""
        self.erase_mode = not self.erase_mode
        self.mode_button.config(text="Mode : gomme" if self.erase_mode else "Mode : peindre")

    def clear(self):
        """Vide le masque courant après confirmation."""
        if messagebox.askyesno("Effacer le masque", "Effacer toutes les zones annotées de cette photo ?"):
            self.mask = Image.new("L", self.original.size, 0)
            self.dirty = True
            self.render()

    def save(self):
        """Sauvegarde le masque en PNG sans toucher à la photo originale."""
        if self.mask.getbbox() is None and not messagebox.askyesno(
            "Masque vide",
            "Aucune zone blanche n'a été peinte. Cette photo n'a-t-elle vraiment aucun bouton ?\n"
            "Oui = enregistrer un masque vide (photo sans bouton). Non = revenir peindre.",
        ):
            return
        path = self.mask_path(self.files[self.index])
        path.parent.mkdir(parents=True, exist_ok=True)
        self.mask.point(lambda value: 255 if value > 0 else 0).save(path)
        self.dirty = False
        self.info.config(text=f"Masque enregistré : {path.relative_to(self.masks_dir)}")

    def move(self, step):
        """Change de photo après avoir demandé quoi faire d'un masque modifié."""
        if self.dirty:
            answer = messagebox.askyesnocancel(
                "Masque non enregistré",
                "Enregistrer le masque avant de changer de photo ?\n"
                "Oui = enregistrer, Non = abandonner les changements, Annuler = rester ici.",
            )
            if answer is None:
                return
            if answer:
                self.save()
        self.index = (self.index + step) % len(self.files)
        self.load_image()

    def previous(self):
        """Passe à la photo précédente."""
        self.move(-1)

    def next(self):
        """Passe à la photo suivante."""
        self.move(1)


def main():
    """Lance l'outil pour le dossier d'images d'acné existant du projet."""
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=project / "data/dataset acne/images")
    parser.add_argument("--masks", type=Path, default=project / "data/segmentation/masks")
    parser.add_argument("--include-annotated", action="store_true",
                        help="Affiche aussi les photos déjà annotées pour les corriger.")
    args = parser.parse_args()
    root = tk.Tk()
    try:
        MaskAnnotator(root, args.images, args.masks, include_annotated=args.include_annotated)
    except (FileNotFoundError, OSError) as error:
        root.destroy()
        parser.error(str(error))
    root.mainloop()


if __name__ == "__main__":
    main()
