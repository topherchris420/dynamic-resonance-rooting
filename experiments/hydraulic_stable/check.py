"""Check all saved predictions against frozen roles and independently rescore both estimands."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from prepare import REFERENCE
from design import LABELS, SEED, group_info, verify_archive
from inference import N_BOOT, permuted_labels


def check(archive, out):
    profile = verify_archive(archive)
    group, _, truth = group_info(profile)
    results = json.loads((out / "results.json").read_text())
    with (REFERENCE / "split.csv").open() as f:
        manifest = list(csv.DictReader(f))
    with (out / "predictions.csv").open() as f:
        by_case = defaultdict(lambda: defaultdict(list))
        for row in csv.DictReader(f):
            by_case[row["case"]][row["arm"]].append(row)
    assert set(by_case) == set(results) == {"primary", "chronological", "virtual", "shuffled_refit"}
    for case, arms in by_case.items():
        role = "chronological" if case == "chronological" else "primary"

        def stable_rows(label, role=role):
            return np.array(
                [i for i, r in enumerate(manifest) if r[role] == label and profile[i, 4] == 0]
            )

        test = stable_rows("test")
        labels = truth.copy()
        if case == "shuffled_refit":
            rng = np.random.default_rng(SEED + 2)
            for part in (stable_rows("train"), test):
                labels[part] = permuted_labels(truth, group, part, rng)
        g = group[test]
        y = labels[test]
        ids, inverse, counts = np.unique(g, return_inverse=True, return_counts=True)
        rng = np.random.default_rng(SEED)
        ranks = y[np.unique(g, return_index=True)[1]]
        picks = np.column_stack(
            [
                rng.choice(np.flatnonzero(ranks == r), size=(N_BOOT, (ranks == r).sum()))
                for r in range(4)
            ]
        )
        pred = {}
        expected_arms = {"combined", "augmented"}
        if case == "primary":
            expected_arms |= {
                "stat",
                "spectral",
                "lag",
                "depth",
                "rooting",
                "drr",
                "combined_depth",
                "combined_rooting",
                "depth_composite",
                "depth_components",
            }
        assert set(arms) == set(results[case]["arms"]["cycle"]) == expected_arms
        for arm, rows in arms.items():
            np.testing.assert_array_equal([int(r["cycle_1based"]) - 1 for r in rows], test)
            np.testing.assert_array_equal([int(r["configuration_1based"]) - 1 for r in rows], g)
            np.testing.assert_array_equal([int(r["target_valve"]) for r in rows], LABELS[y])
            pred[arm] = np.array([LABELS.tolist().index(int(r["predicted_valve"])) for r in rows])
        for mode, weight in (("cycle", np.ones(len(y))), ("configuration", 1 / counts[inverse])):
            saved = results[case]["arms"][mode]
            deleted = {}
            resampled = {}
            for arm, p in pred.items():
                np.testing.assert_allclose(
                    saved[arm]["macro_f1"], f1_score(y, p, average="macro", sample_weight=weight)
                )
                np.testing.assert_allclose(
                    saved[arm]["sensitivity_100_90_80_73"],
                    recall_score(y, p, average=None, sample_weight=weight),
                )
                matrices = np.array(
                    [
                        confusion_matrix(
                            y[g == i], p[g == i], labels=np.arange(4), sample_weight=weight[g == i]
                        )
                        for i in ids
                    ]
                )
                boot = matrices[picks].sum(axis=1)
                resampled[arm] = (
                    2 * boot.diagonal(axis1=1, axis2=2) / (boot.sum(axis=1) + boot.sum(axis=2))
                ).mean(axis=1)
                np.testing.assert_allclose(
                    saved[arm]["ci95"], np.quantile(resampled[arm], [0.025, 0.975]), atol=1e-14
                )
                deleted[arm] = []
                for config in ids:
                    keep = g != config
                    deleted[arm].append(
                        f1_score(y[keep], p[keep], average="macro", sample_weight=weight[keep])
                    )
            for name, value in results[case]["comparisons"][mode].items():
                b, a = name.split("_minus_")
                np.testing.assert_allclose(
                    value["delta"], saved[b]["macro_f1"] - saved[a]["macro_f1"], atol=1e-14
                )
                np.testing.assert_allclose(
                    [value["leave_one_out_delta_by_configuration_1based"][str(i + 1)] for i in ids],
                    np.subtract(deleted[b], deleted[a]),
                    atol=1e-14,
                )
                np.testing.assert_allclose(
                    value["ci95"],
                    np.quantile(resampled[b] - resampled[a], [0.025, 0.975]),
                    atol=1e-14,
                )
    print(
        "All prediction identities, scores, class sensitivities, paired intervals and deletion estimates verified."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.archive, args.out)
