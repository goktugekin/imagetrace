import unittest
import numpy as np
from yerel.harita import render_layers,overlay
class HeatTest(unittest.TestCase):
    def test_empty(self):
        im=np.zeros((111,129,3),np.uint8)
        layers,s=render_layers(im,dict(layers={}))
        self.assertFalse(layers)
        self.assertTrue(np.array_equal(overlay(im,layers,s),im))
    def test_size_boundary(self):
        for h,w in [(211,305),(1300,411)]:
            im=np.full((h,w,3),112,np.uint8)
            m=np.zeros((h,w),bool)
            m[30:100,33:77]=True
            f=np.zeros((5,32,48),np.float32)
            f[:,4:20,5:23]=.9
            local=dict(fields=f,layers={0:m,1:m,2:m,3:m},legacy_color=None,expert_color=True)
            layers,s=render_layers(im,local)
            self.assertEqual(set(layers),set(local['layers']))
            for j in layers:
                self.assertTrue(layers[j].any())
                self.assertEqual(layers[j].shape,m.shape)
                if j in [0,3]:self.assertTrue(np.array_equal(layers[j],m))
            out=overlay(im,layers,s)
            u=np.logical_or.reduce(list(layers.values()))
            self.assertTrue(np.array_equal(out[~u],im[~u]))
            self.assertTrue(np.any(out[u]!=im[u]))

