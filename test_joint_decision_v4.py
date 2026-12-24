"""ImageTrace V4 çoklu uzman karar ve dinamik rapor birim testleri."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src import forensic_explainer as fe
from src.joint_decision import joint_decision

_JARGON_RE = re.compile(
    r"\b(ELA|ORB|SIFT|DQT|RANSAC|HSV|MediaPipe|Laplacian|Gaussian|"
    r"Ensemble|ConvNeXt|ResNet|UNet|PyTorch|Tensor|BAG|SRM|EXIF|HGB|"
    r"Random Forest|V2|V3|V4)\b",
    re.IGNORECASE,
)


def _dummy_features(**overrides) -> dict[str, float]:
    base = {
        "orb_inlier_count": 0.0,
        "sift_inlier_count": 0.0,
        "ela_max_minus_median": 2.0,
    }
    base.update(overrides)
    return base


def _report_text(report: fe.UserAnalysisReport) -> str:
    parts = [report.verdict_title, report.verdict_summary]
    for item in report.findings:
        parts.append(item.title)
        parts.append(item.summary)
    return " | ".join(parts)


class JointDecisionV4Tests(unittest.TestCase):
    def test_legacy_two_arg_compatibility(self):
        self.assertEqual(joint_decision(1, {"alert": False})[0], "Alarm yok")
        self.assertEqual(joint_decision(0, {"alert": True})[0], "Şüpheli")
        self.assertEqual(joint_decision(None, {"alert": False})[0], "İnceleme gerekli")
        d_margin = {"alert": False, "support": 0.19, "threshold": 0.20}
        self.assertEqual(joint_decision(1, d_margin)[0], "Şüpheli")
        self.assertEqual(joint_decision(0, {"alert": True, "support": 0.20, "threshold": 0.20})[0], "Alarm yok")

    def test_incomplete_and_fallback_paths(self):
        for ml, decision in (
            (None, {"alert": False}),
            (0, {}),
            (1, {"alert": True, "fallback": True}),
            (0, {"alert": False, "support": float("nan"), "threshold": 0.2}),
            (1, {"alert": True, "support": 0.3, "threshold": None}),
        ):
            title, _ = joint_decision(
                ml, decision, ai_prob=0.95, ai_threshold=0.60, region_prob=0.9, region_edits=("eyes",)
            )
            self.assertEqual(title, "İnceleme gerekli")

    def test_ai_dominant_over_everything(self):
        title, note = joint_decision(
            1,
            {"alert": True, "support": 0.8, "threshold": 0.2},
            ml_prob=0.90,
            ai_prob=0.91,
            ai_threshold=0.60,
            region_prob=0.88,
            region_edits=("eyes",),
        )
        self.assertEqual(title, "Yapay Zekâ Üretimi")
        self.assertIn("yapay zekâ", note.lower())
        self.assertIn("kopyalama", note.lower())
        self.assertIsNone(_JARGON_RE.search(note))

    def test_jpeg_plus_copy_move_agreement(self):
        title, note = joint_decision(
            1,
            {"alert": True, "support": 0.50, "threshold": 0.20},
            ml_prob=0.65,
            ai_prob=0.45,
            ai_threshold=0.60,
            region_prob=0.52,
            region_edits=("background",),
        )
        self.assertEqual(title, "Şüpheli")
        self.assertIn("kopyalama", note.lower())
        self.assertIn("arka plan", note.lower())

    def test_region_edit_high_confidence_names_regions(self):
        title, note = joint_decision(
            0,
            {"alert": False, "support": 0.05, "threshold": 0.20},
            ml_prob=0.22,
            ai_prob=0.10,
            region_prob=0.79,
            region_edits=("eyes", "waist"),
        )
        self.assertEqual(title, "Şüpheli")
        self.assertIn("göz", note.lower())
        self.assertIn("bel", note.lower())
        self.assertNotIn("eyes", note.lower())

    def test_strong_classic_ml_without_copy_move(self):
        title, note = joint_decision(
            1,
            {"alert": False, "support": 0.05, "threshold": 0.20},
            ml_prob=0.74,
            ml_threshold=0.42,
            ai_prob=0.08,
            region_prob=0.12,
        )
        self.assertEqual(title, "Şüpheli")
        self.assertIn("klasik", note.lower())
        self.assertIn("kopyalama", note.lower())

    def test_borderline_paths_return_review_recommended(self):
        # Borderline AI
        t_ai, n_ai = joint_decision(
            0, {"alert": False, "support": 0.02, "threshold": 0.20},
            ml_prob=0.10, ai_prob=0.46, ai_threshold=0.60, region_prob=0.10,
        )
        self.assertEqual(t_ai, "İncelenmesi Önerilir")
        self.assertIn("yapay zekâ", n_ai.lower())

        # Borderline JPEG Plus margin
        t_mg, n_mg = joint_decision(
            0, {"alert": False, "support": 0.19, "threshold": 0.20},
            ml_prob=0.15, ai_prob=0.05, region_prob=0.10,
        )
        self.assertEqual(t_mg, "İncelenmesi Önerilir")
        self.assertIn("eşiğine", n_mg.lower())

        # Moderate classic ML
        t_cl, n_cl = joint_decision(
            1, {"alert": False, "support": 0.02, "threshold": 0.20},
            ml_prob=0.46, ml_threshold=0.40, ai_prob=0.05, region_prob=0.10,
        )
        self.assertEqual(t_cl, "İncelenmesi Önerilir")
        self.assertIn("klasik", n_cl.lower())

        # Moderate region edit
        t_rg, n_rg = joint_decision(
            0, {"alert": False, "support": 0.02, "threshold": 0.20},
            ml_prob=0.10, ai_prob=0.05, region_prob=0.50, region_edits=("nose",),
        )
        self.assertEqual(t_rg, "İncelenmesi Önerilir")
        self.assertIn("burun", n_rg.lower())

    def test_clean_multi_expert(self):
        title, note = joint_decision(
            0, {"alert": False, "support": 0.01, "threshold": 0.20},
            ml_prob=0.08, ml_threshold=0.42, ai_prob=0.04, ai_threshold=0.60,
            region_prob=0.06, region_edits=(),
        )
        self.assertEqual(title, "Alarm yok")
        self.assertIn("özgünlük garantisi vermez", note.lower())


class ForensicExplainerV4Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.img_path = Path(tmp.name) / "sample.jpg"
        rng = np.random.default_rng(7)
        img = rng.integers(80, 180, (240, 240, 3), dtype=np.uint8)
        # Mild synthetic spot to tempt fallback ELA localization if guards fail
        img[80:120, 90:130] = 240
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        self.assertTrue(ok)
        self.img_path.write_bytes(buf.tobytes())

    def _run(self, **kwargs) -> fe.UserAnalysisReport:
        with (
            patch.object(fe, "_detect_pose_mediapipe", return_value=None),
            patch.object(fe, "_detect_face_mediapipe", return_value=None),
            patch.object(fe, "_detect_face_opencv", return_value=None),
            patch.object(fe, "_detect_person_mask", return_value=None),
            patch.object(fe, "_safe_detailed_keypoints", return_value=None),
            patch.object(fe, "_safe_v3_maps", return_value=None),
        ):
            return fe.analyze_image_for_user(self.img_path, _dummy_features(), **kwargs)

    def test_full_ai_mode_zero_rings_and_distinct_cards(self):
        mask = np.ones((240, 240), dtype=np.float32) * 0.95
        report = self._run(
            model_score=0.92,
            model_label=1,
            ai_result={
                "available": True,
                "p_ai": 0.94,
                "p_real": 0.03,
                "p_classic": 0.03,
                "pred_class": "ai_generated",
                "ai_threshold": 0.60,
            },
            region_result={
                "available": True,
                "edit_prob": 0.88,
                "edit_types": {"eyes": 0.9},
                "top_edits": [("eyes", 0.9)],
                "mask_map": mask,
            },
            jpeg_plus_alert=True,
        )
        self.assertEqual(report.verdict_level, "ai")
        self.assertEqual(report.diagnosis_kind, "ai_generated")
        self.assertEqual(report.verdict_title, "Yapay Zekâ Üretimi Görünüyor")
        self.assertFalse(report.is_localized)
        self.assertEqual(report.regions, ())
        titles = [f.title for f in report.findings]
        self.assertEqual(titles, ["Sentetik Üretim İzleri", "Kamera Doğallığı", "Sahne Bütünlüğü"])
        self.assertIsNone(_JARGON_RE.search(_report_text(report)))

    def test_clean_selfie_guard_suppresses_bogus_rings(self):
        # Force classic suspicion map to have a bright localized square
        fake_map = np.zeros((240, 240), dtype=np.float32)
        fake_map[70:115, 80:125] = 0.95
        with patch.object(fe, "_compute_suspicion_map", return_value=fake_map):
            # Mild classic score (e.g. 0.44 on clean selfie), region expert says clean (0.12)
            report = self._run(
                model_score=0.44,
                model_label=1,
                decision_threshold=0.42,
                region_result={
                    "available": True,
                    "edit_prob": 0.12,
                    "edit_types": {"eyes": 0.05},
                    "top_edits": [("eyes", 0.05)],
                    "mask_map": np.zeros((240, 240), dtype=np.float32),
                },
            )
        self.assertFalse(report.is_localized)
        self.assertEqual(report.regions, ())

    def test_learned_region_mask_extracts_exact_organ_ring(self):
        expected_labels = {
            "eyes": ("Göz çevresi", "eyes_retouch"),
            "nose": ("Burun bölgesi", "nose_reshape"),
            "lips": ("Dudak bölgesi", "lips_edit"),
            "skin": ("Cilt dokusu", "skin_filter"),
            "waist": ("Bel çevresi", "waist_reshape"),
            "background": ("Arka plan", "background_splice"),
        }
        seen_titles: set[str] = set()
        seen_card_sets: set[tuple[str, ...]] = set()
        for key, (label, diag) in expected_labels.items():
            mask = np.zeros((240, 240), dtype=np.float32)
            cv2.circle(mask, (120, 110), 22, 0.92, -1)
            report = self._run(
                model_score=0.18,
                model_label=0,
                region_result={
                    "available": True,
                    "edit_prob": 0.78,
                    "edit_types": {key: 0.85},
                    "top_edits": [(key, 0.85)],
                    "mask_map": mask,
                },
            )
            self.assertEqual(report.diagnosis_kind, diag)
            self.assertTrue(report.is_localized)
            self.assertTrue(report.regions)
            self.assertEqual(report.regions[0].label, label)
            self.assertEqual(report.regions[0].severity, "high")
            self.assertAlmostEqual(report.regions[0].cx, 120 / 239, delta=0.05)
            self.assertAlmostEqual(report.regions[0].cy, 110 / 239, delta=0.05)
            self.assertIsNone(_JARGON_RE.search(_report_text(report)))
            seen_titles.add(report.verdict_title)
            seen_card_sets.add(tuple(f.title for f in report.findings))

        self.assertEqual(len(seen_titles), 6)
        self.assertEqual(len(seen_card_sets), 6)

    def test_copy_move_and_clean_scenes_are_distinct(self):
        copy_rep = self._run(model_score=0.12, model_label=0, jpeg_plus_alert=True)
        self.assertEqual(copy_rep.diagnosis_kind, "copy_move")
        self.assertEqual(copy_rep.verdict_level, "high")

        clean_general = self._run(model_score=0.08, model_label=0)
        self.assertEqual(clean_general.diagnosis_kind, "clean_general")
        self.assertEqual(clean_general.verdict_level, "low")
        self.assertFalse(clean_general.is_localized)

        dummy_face = fe._FaceMasks(
            face_oval=np.ones((240, 240), dtype=np.uint8) * 255,
            eyes=np.zeros((240, 240), dtype=np.uint8),
            eye_ref=np.zeros((240, 240), dtype=np.uint8),
            nose=np.zeros((240, 240), dtype=np.uint8),
            lips=np.zeros((240, 240), dtype=np.uint8),
            skin=np.zeros((240, 240), dtype=np.uint8),
            source="mediapipe",
        )
        with (
            patch.object(fe, "_detect_pose_mediapipe", return_value=None),
            patch.object(fe, "_detect_face_mediapipe", return_value=dummy_face),
            patch.object(fe, "_detect_person_mask", return_value=None),
            patch.object(fe, "_safe_detailed_keypoints", return_value=None),
            patch.object(fe, "_safe_v3_maps", return_value=None),
        ):
            clean_portrait = fe.analyze_image_for_user(
                self.img_path, _dummy_features(), model_score=0.08, model_label=0
            )
        self.assertEqual(clean_portrait.diagnosis_kind, "clean_portrait")
        self.assertNotEqual(
            [f.title for f in clean_portrait.findings],
            [f.title for f in clean_general.findings],
        )
        self.assertNotEqual(
            [f.title for f in copy_rep.findings],
            [f.title for f in clean_portrait.findings],
        )
        self.assertIsNone(_JARGON_RE.search(_report_text(copy_rep)))
        self.assertIsNone(_JARGON_RE.search(_report_text(clean_portrait)))

    def test_borderline_ai_adds_info_card_without_switching_to_ai_mode(self):
        report = self._run(
            model_score=0.10,
            model_label=0,
            ai_result={
                "available": True,
                "p_ai": 0.45,
                "p_real": 0.50,
                "p_classic": 0.05,
                "pred_class": "real",
                "ai_threshold": 0.60,
            },
        )
        self.assertNotEqual(report.verdict_level, "ai")
        self.assertIn("Yapay Zekâ Ön Kontrolü", [f.title for f in report.findings])


if __name__ == "__main__":
    unittest.main()
