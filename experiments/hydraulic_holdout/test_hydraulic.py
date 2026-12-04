import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from design import LABELS, PHYSICAL, group_info, purge
from features import duplicate_pairs, select
from inference import decision, metrics, paired, permuted_labels
from run import guard, verify_lock


class HydraulicTests(unittest.TestCase):
    def test_recurrent_config_and_stability(self):
        p = np.array([[3, 100, 0, 90, 0], [3, 90, 0, 90, 0], [3, 100, 0, 90, 1]])
        group, run, _ = group_info(p)
        self.assertEqual(group[0], group[2])
        self.assertNotEqual(run[0], run[2])
        with self.assertRaises(ValueError):
            guard(np.array([0]), np.array([2]), group, [])

    def test_embargo_and_overlap(self):
        a = purge(np.array([0, 1, 3, 4, 5]), np.array([2]))
        np.testing.assert_array_equal(a, [0, 4, 5])
        with self.assertRaises(ValueError):
            guard(a, np.array([2]), np.arange(6), [(2, 4)])
        with self.assertRaises(ValueError):
            guard(np.array([1]), np.array([2]), np.arange(6), [])

    def test_exact_and_near_and_projected_false_candidate(self):
        m = np.zeros((4, 60))
        m[2, :] = 0.0005
        m[3, 0], m[3, 1] = 0.1, -0.1
        audit = duplicate_pairs({k: m.copy() for k in PHYSICAL})
        self.assertEqual(set(audit["exact_pairs"]), {(0, 1)})
        self.assertEqual(set(audit["near_pairs"]), {(0, 1), (0, 2), (1, 2)})

    def test_virtual_exclusion_and_augmentation(self):
        cols = [
            ("stat", "PS1", "m"),
            ("stat", "CE", "m"),
            ("depth", "PS1", "c"),
            ("rooting", "PS1-PS2", "lag"),
        ]
        np.testing.assert_array_equal(select(cols, "combined", False), [0])
        np.testing.assert_array_equal(select(cols, "augmented", False), [0, 2, 3])
        np.testing.assert_array_equal(select(cols, "augmented", True), [0, 1, 2, 3])

    def test_metrics_and_cluster_bootstrap(self):
        y = np.repeat(np.arange(4), 8)
        pred = y.copy()
        pred[:3] = 2
        v = metrics(y, pred)
        self.assertAlmostEqual(v["macro_f1"], f1_score(y, pred, average="macro"))
        self.assertAlmostEqual(
            v["quadratic_kappa"], cohen_kappa_score(y, pred, weights="quadratic")
        )
        group = np.repeat(np.arange(16), 2)
        same = paired(y, pred, pred, group)
        self.assertEqual(same["ci95"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            paired(y, pred, pred, y)

    def test_group_permutation(self):
        g = np.repeat(np.arange(12), [1, 2, 3] * 4)
        y = g % 4
        fake = permuted_labels(y, g, np.arange(len(g)), np.random.default_rng(11))
        first = np.unique(g, return_index=True)[1]
        np.testing.assert_array_equal(np.sort(fake[first]), np.sort(y[first]))
        self.assertTrue(all(np.unique(fake[g == i]).size == 1 for i in set(g)))

    def test_decision_boundaries(self):
        self.assertEqual(decision(0.02, 0.001, 0.04), "supported")
        self.assertEqual(decision(0.02, 0, 0.04), "inconclusive")
        self.assertEqual(decision(0.01, -0.01, 0.019), "not_supported")
        self.assertEqual(decision(-0.02, -0.03, -0.001), "evidence_against")
        self.assertEqual(decision(0.01, -0.01, 0.02), "inconclusive")

    def test_frozen_edit_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "freeze.json").write_text('{"files_from_repo_root":{"a":"wrong"}}')
            (p / "a").write_text("modified")
            with patch("run.HERE", p), patch("run.ROOT", p), self.assertRaisesRegex(
                ValueError, "differs"
            ):
                verify_lock()


if __name__ == "__main__":
    unittest.main()
