import unittest
from unittest.mock import patch
import numpy as np
import torch
from yerel import renk
from src import decision_pipeline as dp


class RenkTest(unittest.TestCase):
    def test_valid_features(self):
        for size in [(103,167),(1200,360)]:
            f=renk.color_features(np.full((*size,3),128,np.uint8))
            self.assertEqual(f.shape[0],64)
            self.assertTrue(np.isfinite(f).all())
            self.assertLessEqual(max(f.shape[1:]),120)

    def test_weak_and_single_peak(self):
        f=torch.zeros(1,1,32,48)
        f[0,0,10,12]=1
        self.assertIsNone(renk.extract_mask(f,3,.75,(240,320))[1])
        f.fill_(.75)
        self.assertIsNone(renk.extract_mask(f,3,.75,(240,320))[1])

    def test_mask_locations(self):
        f=torch.zeros(1,1,32,48)
        f[0,0,8:20,16:27]=.99
        f[0,0,22:27,32:40]=.54
        _,mask=renk.extract_mask(f,3,.8,(321,481))
        self.assertEqual(mask.shape,(321,481))
        self.assertTrue(mask[120,210])
        self.assertFalse(mask[240,350])
        self.assertEqual(mask.dtype,np.bool_)

    def test_corrupt(self):
        for threshold in (float("nan"),-.1,1.3):
            with self.assertRaises(ValueError):
                renk.extract_mask(torch.ones(1,1,32,48),4,threshold,(240,320))
        with self.assertRaises(ValueError):
            renk.extract_mask(torch.full((1,1,32,48),float("nan")),4,.7,(240,320))

    def test_model_files_in_session_key(self):
        for filename in (*renk.WEIGHTS,"renk.json"):
            self.assertIn(renk.HERE/filename,dp.FILES)

    def test_colour_needs_support(self):
        from yerel.analiz import combine
        data=dict(layers={2:True},legacy_color=None)
        self.assertEqual(combine(('Alarm yok',''),data,.2,.63)[0],'İncelenmesi Önerilir')
        self.assertEqual(combine(('İncelenmesi Önerilir',''),data,.7,.63)[0],'Şüpheli')
        self.assertEqual(combine(('Şüpheli',''),data,.2,.63)[0],'Şüpheli')
        data['legacy_color']=True
        self.assertEqual(combine(('Alarm yok',''),data,.2,.63)[0],'Şüpheli')
