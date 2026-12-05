"""Fast fixtures; the archive replay is a separate test, not a CI download."""

import unittest

import numpy as np

from spectral import extract
from study import ranked_columns, summarize


class Controls(unittest.TestCase):
    def test_selector_ignores_heldout_inputs_and_labels(self):
        rng = np.random.default_rng(44)
        y = np.tile(np.arange(4), 20)
        x = rng.normal(size=(80, 10))
        tr = np.arange(60)
        x[tr, 7] = y[tr]
        expected = ranked_columns(x, y, tr, 1)
        np.testing.assert_array_equal(expected, [7])
        x[60:] *= 1e5
        y[60:] = 0
        np.testing.assert_array_equal(ranked_columns(x, y, tr, 1), expected)

    def test_cycle_local_spectra_distinguish_tones_and_ignore_other_cycles(self):
        t = np.arange(600) / 10
        a = np.array([np.sin(2 * np.pi * t), np.sin(2 * np.pi * 2 * t), np.zeros(len(t))])
        keys, x = extract({"X": a}, {"X": 10}, ["X"])
        peak = keys.index(("spectral_plus", "X", "fft60s_peak_hz"))
        np.testing.assert_allclose(x[:, peak], [1, 2, 0])
        a[1:] *= 10
        _, changed = extract({"X": a}, {"X": 10}, ["X"])
        np.testing.assert_array_equal(changed[0], x[0])
        self.assertTrue(np.isfinite(changed).all())

    def test_configuration_weighting_differs_with_unequal_cluster_sizes(self):
        g = np.repeat(np.arange(16), [7] + [1] * 15)
        y = g // 4
        bad = y.copy()
        bad[g == 0] = 1
        report = summarize(y, g, {"bad": bad, "good": y}, [("bad", "good")])
        cycle, group = report["cycle"], report["configuration"]
        self.assertEqual(group["arms"]["good"]["macro_f1"], 1.0)
        self.assertLess(cycle["arms"]["bad"]["macro_f1"], group["arms"]["bad"]["macro_f1"])
        self.assertGreater(cycle["contrasts"]["good minus bad"]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
