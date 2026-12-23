import unittest

from src.joint_decision import joint_decision


class JointDecisionTests(unittest.TestCase):
    def test_agreement_and_disagreement(self):
        for ml, plus, expected in [
            (1, True, "Şüpheli"),
            (0, False, "Alarm yok"),
            (1, False, "İnceleme gerekli"),
            (0, True, "İnceleme gerekli"),
        ]:
            with self.subTest(ml=ml, plus=plus):
                self.assertEqual(joint_decision(ml, {"alert": plus})[0], expected)

    def test_incomplete_analysis(self):
        for ml, data in [(None, {"alert": False}), (0, {}), (1, {"alert": True, "fallback": True})]:
            self.assertEqual(joint_decision(ml, data)[0], "İnceleme gerekli")
