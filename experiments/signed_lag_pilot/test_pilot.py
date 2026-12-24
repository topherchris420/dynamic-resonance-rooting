"""Focused checks; run directly with PYTHONPATH=src."""

import unittest

import numpy as np

from run import ARMS, CHANGE, FIT, score, signed_pair, simulate, transformed_blocks


class PilotTests(unittest.TestCase):
    def test_retains_polarity_and_direction_at_known_delay(self):
        x = np.random.default_rng(55).normal(size=300)
        y = np.r_[0, 0, -x[:-2]]
        np.testing.assert_allclose(signed_pair(x, y)[1], -1.0)
        self.assertLess(abs(signed_pair(y, x)[1]), 0.2)
        self.assertEqual(signed_pair(np.full(x.shape, 1000.1), y), [0.0] * 3)

    def test_future_data_cannot_change_prior_scores(self):
        x = simulate(1, "stable")
        y = x.copy()
        y[CHANGE:] *= -400
        times, a = score(x)
        times2, b = score(y)
        np.testing.assert_array_equal(times, times2)
        for name in ARMS:
            np.testing.assert_array_equal(a[name][times < CHANGE], b[name][times < CHANGE])

    def test_whitening_fit_does_not_use_monitoring_samples(self):
        a = simulate(2, "stable")
        b = a.copy()
        b[FIT:] += 1000
        for x, y in zip(transformed_blocks(a), transformed_blocks(b)):
            np.testing.assert_array_equal(x[:FIT], y[:FIT])

    def test_invalid_input_refused(self):
        a = simulate(3, "stable")
        a[123, 0] = np.nan
        with self.assertRaises(ValueError):
            score(a)
        with self.assertRaises(ValueError):
            score(a[:-1])


if __name__ == "__main__":
    unittest.main()
