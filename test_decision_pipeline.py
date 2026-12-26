import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import app
from src import decision_pipeline as dp
from src.forensic_explainer import UserAnalysisReport
from scripts.verify_v4_pipeline import _shared_batch


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.image = Path("demo_samples/demo_original.jpg")
        self.raw = self.image.read_bytes()
        self.rgb = np.zeros((8,8,3), np.uint8)
        self.report = UserAnalysisReport("high", "önceki", "eski", 83, "nature", "Doğa", True, ("ring",), ())
        self.args = dict(report=self.report, rgb=self.rgb, label=0, score=.22, threshold=.63,
                         jpeg={"alert":False}, ai=dict(available=True,p_ai=.2,ai_threshold=.66),
                         region=dict(available=True,edit_prob=.95,edit_types={"eyes":.97}))
        self.local = dict(layers={},peaks=[.1]*4,splice_support=False)

    def decide(self, title, **changes):
        with patch.object(dp.analiz, "analyze", return_value=self.local):
            base, joint, local, report = dp.resolve(**(self.args | changes))
        self.assertEqual(title, joint[0])
        self.assertEqual(joint,(report.verdict_title, report.verdict_summary))
        return report

    def test_no_false_clean_when_missing(self):
        for model in ("bundle", "ai_bundle", "region_bundle"):
            models = dict(bundle={},ai_bundle={},region_bundle={})
            models[model] = None
            result = app.analyze_combined(self.raw, **models)
            self.assertFalse(result["complete"])
            self.assertEqual(result["joint_decision"][0],dp.INCOMPLETE)
            self.assertIsNone(result["user_report"])

    def test_files_checked_before_inference(self):
        with patch.object(dp, "FILES", (Path("missing_network.pt"),)):
            result = app.analyze_combined(self.raw, {}, ai_bundle={},region_bundle={})
            self.assertIn("missing_network", result["joint_decision"][1])
            with self.assertRaises(RuntimeError):
                _shared_batch([self.image], {}, {}, {})

    def test_bad_outputs(self):
        for change in [dict(score=float("nan")), dict(score=.8), dict(score=True), dict(label=None),
                       dict(ai=None),dict(region={"available":False}), dict(region=None),
                       dict(ai=dict(available=True,p_ai=1.5,ai_threshold=.66)),
                       dict(jpeg={"alert":True,"fallback":True}), dict(jpeg={}),
                       dict(jpeg={"alert":False,"threshold":.3}),
                       dict(jpeg={"alert":False,"threshold":.3,"support":.7})]:
            with self.subTest(change=change), self.assertRaises(dp.Unavailable):
                dp.resolve(**(self.args | change))

    def test_partial_failure_with_strong_alarm(self):
        with patch.object(dp.analiz, "analyze", side_effect=RuntimeError()), self.assertRaises(dp.Unavailable):
            dp.resolve(**(self.args | dict(label=1,score=.95)))

    def test_no_fake_local_negative(self):
        self.local["peaks"][1] = float("nan")
        with self.assertRaises(dp.Unavailable):
            self.decide(dp.CLEAR)

    def test_nonhuman(self):
        report = self.decide(dp.CLEAR)
        self.assertFalse(report.regions)
        self.assertEqual(report.verdict_level, "low")

    def test_portrait(self):
        report = dp.replace(self.report,scene_type="portrait")
        self.assertTrue(self.decide(dp.ALARM, report=report).regions)
        self.args["region"]["edit_types"]["eyes"] = .2
        self.assertFalse(self.decide(dp.REVIEW, report=report).regions)

    def test_ai_priority(self):
        self.args["ai"]["p_ai"] = .86
        with patch.object(dp.analiz,"analyze") as local:
            result = dp.resolve(**(self.args | dict(jpeg={"alert":True})))
            local.assert_not_called()
        self.assertEqual(result[1][0], dp.AI)
        self.assertFalse(result[3].regions)

    def test_moderate_ai_with_copy_alert_is_alarm_not_ai(self):
        self.args["ai"]["p_ai"] = .78
        report = self.decide(dp.ALARM, jpeg={"alert": True})
        self.assertEqual(report.diagnosis_kind, "suspicious")

    def test_moderate_ai_with_classic_only_stays_ai(self):
        self.args["ai"]["p_ai"] = .78
        self.decide(dp.AI, label=1, score=.82)

    def test_conflicting_copy_boundary(self):
        for support in (.48,.5,.52):
            self.decide(dp.REVIEW,jpeg=dict(alert=support>=.5,threshold=.5,support=support))
        self.decide(dp.ALARM,jpeg=dict(alert=True,threshold=.5,support=.53))
        self.decide(dp.ALARM,jpeg=dict(alert=True,threshold=.5,support=.51),score=.7,label=1)

    def test_local_corroboration(self):
        self.local["layers"][3] = np.ones((8,8),bool)
        self.decide(dp.REVIEW)
        self.local["splice_support"] = True
        self.decide(dp.ALARM)

    def test_classic_levels(self):
        self.decide(dp.REVIEW,label=1,score=.63)
        self.decide(dp.ALARM,label=1,score=.85)

    def test_isolated_classic_alarm_review(self):
        self.decide(dp.REVIEW,label=1,score=.80)
        self.decide(dp.ALARM,label=1,score=.85)
        self.decide(dp.ALARM,label=1,score=.80,jpeg=dict(alert=True))

    def test_moderate_ai_alone(self):
        self.args["ai"]["p_ai"]=.75
        self.decide(dp.REVIEW)
        self.args["ai"]["p_ai"]=.85
        self.decide(dp.AI)

    def test_moderate_ai_with_local_evidence(self):
        self.args["ai"]["p_ai"]=.75
        self.local["layers"][1]=np.ones((8,8),bool)
        self.decide(dp.ALARM)

    def test_moderate_ai_failed_local_scan(self):
        self.args["ai"]["p_ai"]=.75
        with patch.object(dp.analiz,"analyze",side_effect=RuntimeError()), self.assertRaises(dp.Unavailable):
            dp.resolve(**self.args)

    def test_classic_with_region_support(self):
        self.decide(dp.ALARM,label=1,score=.8,report=dp.replace(self.report,scene_type="portrait"))
