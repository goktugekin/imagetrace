"""ImageTrace özellik sözleşmesini yerel ve deterministik örneklerle doğrula."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src import features as f


class FeatureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "görüntü.png"

    def write_image(self, image):
        ok, data = cv2.imencode(".png", image)
        self.assertTrue(ok)
        self.path.write_bytes(data.tobytes())

    def test_copy_move_and_schema(self):
        img = np.random.default_rng(12).integers(0, 256, (320, 320), dtype=np.uint8)
        img[172:300, 172:300] = img[20:148, 20:148]
        self.write_image(img)
        with patch.object(f.ip, "_read_image", wraps=f.ip._read_image) as reader:
            row = f.extract_features_v2(str(self.path))
            reader.assert_called_once_with(self.path)
        names = tuple(f"{m}_{k}" for m in ("orb","sift")
                      for k in ("keypoint_count","match_count","inlier_count","inlier_ratio"))
        self.assertEqual(len(f.FEATURE_NAMES_V1), 13)
        self.assertEqual(f.FEATURE_NAMES_V2, f.FEATURE_NAMES_V1 + names)
        self.assertEqual(tuple(row), f.FEATURE_NAMES_V2)
        self.assertTrue(all(math.isfinite(v) for v in row.values()))
        self.assertEqual({k:row[k] for k in f.FEATURE_NAMES_V1}, f.extract_features_v1(str(self.path)))
        for m in ("orb","sift"):
            n, pairs, valid, ratio = [row[k] for k in names if k.startswith(m+"_")]
            self.assertTrue(all(type(v) is int for v in (n, pairs, valid)))
            self.assertTrue(n >= pairs >= valid >= 4)
            self.assertEqual(ratio, valid / pairs)

    def test_no_points(self):
        for shape in ((1,1), (65,93)):
            self.write_image(np.full(shape, 100, np.uint8))
            row = f.extract_features_v2(str(self.path))
            self.assertEqual(list(row.values())[13:], [0,0,0,0.0]*2)

    def test_current_schema(self):
        from src.vision_bridge import FEATURE_NAMES
        self.write_image(np.random.default_rng(12).integers(0, 256, (256, 256), dtype=np.uint8))
        row = f.extract_features(str(self.path))
        self.assertEqual(tuple(row), FEATURE_NAMES)
        self.assertEqual(len(row), 33)
        self.assertTrue(all(math.isfinite(value) for value in row.values()))

    def test_unreadable(self):
        for data in (None, b"", b"invalid"):
            if data is not None:
                self.path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "Görüntü okunamadı"):
                f.extract_features(str(self.path))


if __name__ == "__main__":
    unittest.main()
