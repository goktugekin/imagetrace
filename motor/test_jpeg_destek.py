"""JPEG Plus giriş sözleşmesi ve güvenli geri dönüş kontrolleri."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ince_motor import region_quality
from astra_kalite import quality
from jpeg_destek import classify, apply_filter, measurements, parameters
sys.path.pop(0)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.blank = np.zeros((64, 64, 3), np.uint8)
        self.heat = np.ones((64, 64), np.uint8)

    def test_routes(self):
        for q in [70, 75, 85, 90, 95, 100]:
            data = cv2.imencode('.jpg', self.blank, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
            self.assertEqual(quality(data), q if q in (75, 85) else None)
            self.assertEqual(region_quality(data, quality(data)), q if q in (75, 85, 95) else None)
        self.assertIsNone(region_quality(cv2.imencode('.png', self.blank)[1].tobytes(), None))

    def test_missing_alignment(self):
        data = cv2.imencode('.jpg', self.blank)[1].tobytes()
        x, photo = measurements(data, self.heat, dict(regions=[], refined=True))
        self.assertEqual(len(x), 25)
        self.assertEqual(x[10], 1)
        self.assertIsNone(photo)
        self.assertEqual(classify(x, photo)['filter_mode'], 'base')
        self.assertEqual(len(parameters('combined')[2]), 25)

    def test_rejected_candidate(self):
        decision = dict(alert=True, region_quality=95)
        with patch('jpeg_destek.measurements', return_value=([0]*25, None)), \
             patch('jpeg_destek.classify', return_value=dict(alert=False, filter_mode='base')):
            result = apply_filter(b'', self.heat, decision)
        self.assertTrue(decision['raw_alert'])
        self.assertFalse(decision['alert'])
        self.assertFalse(result.any())
        self.assertTrue(self.heat.any())

    def test_no_candidate_or_unsupported(self):
        for alert,q in [(False,95),(True,None)]:
            d = dict(alert=alert,region_quality=q)
            heat = apply_filter(b'', self.heat, d)
            self.assertEqual(d['filter_mode'], 'skipped')
            self.assertEqual(bool(heat.any()), alert)
