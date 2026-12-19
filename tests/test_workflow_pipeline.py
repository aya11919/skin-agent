"""Tests unitaires du pipeline sans modèle chargé ni appel à Groq."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from src.pipeline import process_product_choice, resolve_model_path, run_pipeline


class TestSkinPipeline(unittest.TestCase):
    def test_resolve_model_prefers_finetuned_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            (models / "unet_skin_finetuned_v2.pth").touch()
            (models / "pretrained_acne_unet_mobilenet_v2.pth").touch()

            self.assertEqual(
                resolve_model_path(models), models / "unet_skin_finetuned_v2.pth"
            )

    @patch("src.pipeline.process_product_choice")
    @patch("src.pipeline.predict_mask", return_value=np.zeros((10, 10), dtype=np.uint8))
    @patch("src.pipeline._ensure_model_loaded")
    def test_run_pipeline_stops_when_no_problem(
        self, _load_model, _predict_mask, branch
    ):
        result = run_pipeline(Image.new("RGB", (10, 10)), has_existing_product=False)

        self.assertEqual(result["status"], "no_problem")
        self.assertFalse(result["has_problem"])
        branch.assert_not_called()

    @patch("src.pipeline.predict_mask", return_value=np.ones((10, 10), dtype=np.uint8))
    @patch("src.pipeline._ensure_model_loaded")
    def test_run_pipeline_asks_product_choice_after_detection(self, *_mocks):
        result = run_pipeline(Image.new("RGB", (10, 10)))

        self.assertEqual(result["status"], "choice_required")
        self.assertTrue(result["has_problem"])

    def test_existing_product_without_photo_requests_label_image(self):
        result = process_product_choice("acné", has_existing_product=True)

        self.assertEqual(result["status"], "needs_product_photo")
        self.assertIn("INCI", result["message"])

    @patch("src.pipeline.evaluate_product", return_value={"verdict": "adapté"})
    @patch("src.pipeline.extract_ingredients", return_value=["AQUA", "GLYCERIN"])
    def test_existing_product_uses_ocr_then_llm(self, extract, evaluate):
        result = process_product_choice("acné", True, product_image=b"etiquette")

        extract.assert_called_once_with(b"etiquette")
        evaluate.assert_called_once_with(["AQUA", "GLYCERIN"], "acné")
        self.assertEqual(result["status"], "product_evaluated")

    @patch(
        "src.pipeline.recommend_products",
        return_value={"produits": [{"nom": "Produit réel"}], "avertissement": "Avis informatif."},
    )
    @patch("src.pipeline.filter_products", return_value=pd.DataFrame({"nom": ["Produit réel"]}))
    def test_no_existing_product_filters_then_recommends(self, filter_catalog, recommend):
        result = process_product_choice("acné", has_existing_product=False)

        filter_catalog.assert_called_once_with("acné")
        recommend.assert_called_once_with("acné", filter_catalog.return_value)
        self.assertEqual(result["status"], "products_recommended")
        self.assertEqual(result["recommendations"][0]["nom"], "Produit réel")

    @patch("src.pipeline.extract_ingredients", return_value=[])
    def test_unreadable_label_does_not_call_llm(self, _extract):
        with patch("src.pipeline.evaluate_product") as evaluate:
            result = process_product_choice("acné", True, product_image=b"photo")

        self.assertEqual(result["status"], "ingredients_not_found")
        evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
