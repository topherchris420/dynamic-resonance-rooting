import unittest

import numpy as np
from sklearn.metrics import f1_score

from benchmark import columns, roles, summarize
from inference import paired


class StableTests(unittest.TestCase):
    def test_filter_never_restores_an_embargoed_row(self):
        roles_outer = np.array(["train", "excluded", "test", "test", "train"])
        manifest = {"primary": roles_outer}
        for i in range(1, 5):
            manifest[f"primary_cv{i}"] = np.array(
                ["train", "excluded", "excluded", "excluded", "validation"]
            )
        stable = np.array([True, True, False, True, True])
        (tr, te), cv = roles(manifest, stable, "primary")
        np.testing.assert_array_equal(tr, [0, 4])
        np.testing.assert_array_equal(te, [3])
        for train, validation in cv:
            np.testing.assert_array_equal(train, [0])
            np.testing.assert_array_equal(validation, [4])

    def test_ablation_masks(self):
        keys = [
            ("depth", "PS1", "composite"),
            ("depth", "PS1", "component"),
            ("stat", "PS1", "mean"),
            ("rooting", "edge", "lag"),
            ("depth", "CE", "composite"),
        ]
        for arm, want in (
            ("combined_depth", [0, 1, 2]),
            ("combined_rooting", [2, 3]),
            ("depth_composite", [0]),
            ("depth_components", [1]),
        ):
            np.testing.assert_array_equal(columns(keys, arm, False), want)

    def test_unequal_cluster_sizes_and_paired_draws(self):
        counts = np.tile([20, 1, 2, 3], 4)
        groups = np.repeat(np.arange(16), counts)
        y = groups // 4
        a = np.where(groups % 4 == 0, (y + 1) % 4, y)
        result = summarize(y, groups, {"combined": a, "augmented": y})
        comp = "augmented_minus_combined"
        np.testing.assert_allclose(
            result["comparisons"]["cycle"][comp]["ci95"], paired(y, a, y, groups)["ci95"]
        )
        cfg = result["arms"]["configuration"]["combined"]
        self.assertAlmostEqual(
            cfg["macro_f1"], f1_score(y, a, average="macro", sample_weight=1 / counts[groups])
        )
        np.testing.assert_allclose(cfg["sensitivity_100_90_80_73"], np.full(4, 0.75))
        # Here each configuration has a single prediction. One vote per
        # configuration therefore gives the equal-configuration bootstrap exactly.
        idx = np.unique(groups, return_index=True)[1]
        np.testing.assert_allclose(
            result["comparisons"]["configuration"][comp]["ci95"],
            paired(y[idx], a[idx], y[idx], groups[idx])["ci95"],
            atol=1e-14,
        )
