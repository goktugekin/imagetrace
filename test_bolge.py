import unittest
import numpy as np
from yerel.analiz import combine,overlay,analyze
class LocalTest(unittest.TestCase):
    def test_preserve(self):
        for title in ['Alarm yok','Şüpheli','İncelenmesi Önerilir']:
            self.assertEqual(combine((title,'x'),{'layers':{}},0,.63),(title,'x'))
    def test_scope(self):
        for title in ['Yapay Zekâ Üretimi','İnceleme gerekli']:
            self.assertEqual(combine((title,'x'),{'layers':{0:True}},0,.63),(title,'x'))
    def test_splice(self):
        info=dict(layers={3:True},splice_support=False)
        self.assertEqual(combine(('Alarm yok',''),info,.2,.63)[0],'İncelenmesi Önerilir')
        self.assertEqual(combine(('Alarm yok',''),info,.64,.63)[0],'Şüpheli')
    def test_local(self):
        for i in range(3):
            self.assertEqual(combine(('Alarm yok',''),dict(layers={i:True},splice_support=False),0,.63)[0],'Şüpheli')
    def test_bounds(self):
        with self.assertRaises(ValueError):analyze(np.zeros((50,200,3),np.uint8))
        a=np.full((160,160,3),60,np.uint8)
        mask=np.zeros((160,160),bool)
        mask[40:70,30:45]=True
        v=overlay(a,{1:mask})
        assert np.array_equal(v[~mask],a[~mask]) and np.any(v[mask]!=60)

