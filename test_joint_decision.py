import unittest
from src.joint_decision import joint_decision


class JointDecisionTests(unittest.TestCase):
    def test_priority(self):
        for ml, plus, expected in [(1, True, 'Şüpheli'), (0, False, 'Alarm yok'),
                                   (1, False, 'Alarm yok'), (0, True, 'Şüpheli')]:
            self.assertEqual(joint_decision(ml, {'alert':plus})[0], expected)

    def test_margin(self):
        for score, ml, expected in [
            (0.17, 1, 'Alarm yok'), (0.19, 1, 'Şüpheli'),
            (0.21, 0, 'Alarm yok'), (0.23, 0, 'Şüpheli'),
            (0.20, 1, 'Şüpheli'), (0.20, 0, 'Alarm yok'),
        ]:
            d = dict(alert=score >= 0.2, support=score, threshold=0.2)
            self.assertEqual(joint_decision(ml, d)[0], expected)

    def test_incomplete_analysis(self):
        for ml, data in [(None, {'alert':False}), (0, {}), (1, {'alert':True,'fallback':True}),
                         (0,dict(alert=True,threshold=0.2,support=float('nan')))]:
            self.assertEqual(joint_decision(ml, data)[0], 'İnceleme gerekli')
