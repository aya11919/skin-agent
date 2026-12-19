"""
===============================================================
  SKIN AGENT - Tests automatisés (Garde-fous, Actifs, OCR)
  Usage : python -m unittest discover -s tests -v
===============================================================
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.actifs import recommend_actives
from src.utils.garde_fous import check_ingredients_safety, check_vision_guardrails
from src.utils.ocr import parse_inci_ingredients


class TestGardeFous(unittest.TestCase):
    def test_suspicious_lesion_blocks_recommendations(self):
        vision = {"alert_dermatologist": True, "confidence": 0.85}
        res = check_vision_guardrails(vision)
        self.assertFalse(res["allow_product_recommendation"])
        self.assertEqual(res["status"], "ALERTE_DERMATOLOGUE")
        self.assertIn("dermatologue", res["message"].lower())

        rec = recommend_actives("19-24", "Oily", "Acne", vision_alert=True)
        self.assertFalse(rec["allowed"])
        self.assertEqual(rec["recommendations"], [])

    def test_low_confidence_flags_out_of_dataset(self):
        vision = {"alert_dermatologist": False, "confidence": 0.35}
        res = check_vision_guardrails(vision)
        self.assertTrue(res["allow_product_recommendation"])
        self.assertEqual(res["status"], "HORS_DATASET_PROBABLE")

    def test_pregnancy_blocks_retinol_and_salicylic_acid(self):
        safety = check_ingredients_safety(
            ["NIACINAMIDE", "RETINOL", "SALICYLIC ACID"], pregnant=True
        )
        self.assertFalse(safety["is_compatible"])
        self.assertEqual(len(safety["blocked"]), 2)

    def test_allergy_blocks_matching_ingredient(self):
        safety = check_ingredients_safety(
            ["AQUA", "NIACINAMIDE", "ZINC PCA"], allergies=["niacinamide"]
        )
        self.assertFalse(safety["is_compatible"])
        self.assertEqual(len(safety["blocked"]), 1)


class TestActifsAndOCR(unittest.TestCase):
    def test_recommend_actives_returns_results(self):
        res = recommend_actives(
            age_group="19-24",
            skin_type="Oily",
            concern="Acne",
            sensitive_skin=False,
            pregnant=False,
        )
        self.assertTrue(res["allowed"])
        self.assertGreater(res["count"], 0)

    def test_recommend_actives_filters_pregnancy(self):
        res = recommend_actives(
            age_group="25-36",
            skin_type="Normal",
            concern="Wrinkles",
            pregnant=True,
        )
        self.assertTrue(res["allowed"])
        for item in res["recommendations"]:
            ings_upper = " ".join(item["ingredients"]).upper()
            self.assertNotIn("RETINOL", ings_upper)

    def test_parse_inci_ingredients(self):
        lines = ["INGREDIENTS: Aqua, Niacinamide, Salicylic Acid; Parfum"]
        parsed = parse_inci_ingredients(lines)
        self.assertEqual(parsed, ["AQUA", "NIACINAMIDE", "SALICYLIC ACID", "PARFUM"])


if __name__ == "__main__":
    unittest.main()
