import unittest

from placement_summary import placement_bucket, summarize_placement


class PlacementSummaryTests(unittest.TestCase):
    def test_completed_placement_is_independent_of_numerical_validation(self):
        for validation in ("PASS", "MISMATCH", "UNVERIFIED"):
            with self.subTest(validation=validation):
                case = {"executed": True, "placement": "DIRECT", "validation": validation}
                self.assertEqual(placement_bucket(case), "On target")

    def test_fallback_and_mixed_runs_share_a_dashboard_column(self):
        cases = [
            {"executed": True, "placement": "FALLBACK"},
            {"executed": True, "placement": "MIXED"},
            {"executed": True, "placement": "UNKNOWN"},
            {"executed": False, "placement": "DIRECT"},
        ]
        self.assertEqual(summarize_placement(cases), [4, "0 (0.0%)", "2 (50.0%)", "2 (50.0%)"])
