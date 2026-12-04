"""Read-only independent scoring checks on saved predictions and an optional second run."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    recall_score,
)

from design import HERE, LABELS, SEED, digest, verify_archive

ARTIFACTS = ["audit.json", "features.json", "predictions.csv", "results.json", "tuning.json"]


def check_interval(groups, true, predictions, comparison):
    # Count each resampled configuration's multiplicity, then weight its confusion
    # matrix. This is independent of the runner's array of copied configurations.
    ids, first = np.unique(groups, return_index=True)
    counts = np.zeros((9999, len(ids)), dtype=int)
    rng = np.random.default_rng(SEED)
    for label in LABELS:
        group_cols = np.flatnonzero(true[first] == label)
        draws = rng.choice(group_cols, (9999, len(group_cols)), replace=True)
        for col in group_cols:
            counts[:, col] = np.count_nonzero(draws == col, axis=1)
    series = []
    for pred in predictions:
        by_group = np.array(
            [confusion_matrix(true[groups == g], pred[groups == g], labels=LABELS) for g in ids]
        )
        cm = (counts @ by_group.reshape(len(ids), 16)).reshape(-1, 4, 4)
        tp = np.diagonal(cm, axis1=1, axis2=2)
        fp, fn = cm.sum(axis=1) - tp, cm.sum(axis=2) - tp
        series.append(np.mean(tp / (tp + 0.5 * (fp + fn)), axis=1))
    np.testing.assert_allclose(
        np.percentile(series[1] - series[0], [2.5, 97.5]), comparison["ci95"], atol=1e-14
    )
    values = [f1_score(true, pred, labels=LABELS, average="macro") for pred in predictions]
    np.testing.assert_allclose(values[1] - values[0], comparison["delta"], atol=1e-14)


def check(archive, actual, replay):
    profile = verify_archive(archive)
    with (HERE / "split.csv").open() as f:
        manifest = list(csv.DictReader(f))
    with (actual / "predictions.csv").open() as f:
        records = list(csv.DictReader(f))
    report = json.loads((actual / "results.json").read_text())
    checked = 0
    for case, output in report.items():
        split = "chronological" if case == "chronological" else "primary"
        expected = [int(r["cycle_1based"]) for r in manifest if r[split] == "test"]
        if "arms" not in output:
            if output.get("reason") != "insufficient configurations":
                raise ValueError("Unknown withheld case")
            continue
        primary_preds = {}
        for arm, saved in output["arms"].items():
            rows = [r for r in records if r["arm"] == arm and r["case"] == case]
            cycles = [int(r["cycle_1based"]) for r in rows]
            np.testing.assert_array_equal(cycles, expected)
            groups = np.array([int(r["configuration_1based"]) for r in rows])
            true = np.array([int(r["target_valve"]) for r in rows])
            pred = np.array([int(r["predicted_valve"]) for r in rows])
            for cycle, g in zip(cycles, groups, strict=True):
                if g != int(manifest[cycle - 1]["configuration_1based"]):
                    raise ValueError("Prediction configuration differs from manifest")
            actual_labels = profile[np.array(cycles) - 1, 1]
            if case == "shuffled_refit":
                _, first = np.unique(groups, return_index=True)
                np.testing.assert_array_equal(np.sort(true[first]), np.sort(actual_labels[first]))
                if any(len(set(true[groups == g])) != 1 for g in set(groups)):
                    raise ValueError("Permuted label changed within configuration")
            else:
                np.testing.assert_array_equal(true, actual_labels)
            kwargs = {"labels": LABELS}
            np.testing.assert_allclose(
                f1_score(true, pred, average="macro", **kwargs), saved["macro_f1"], atol=1e-14
            )
            np.testing.assert_allclose(
                recall_score(true, pred, average=None, **kwargs), saved["recall_order_100_90_80_73"]
            )
            np.testing.assert_array_equal(
                confusion_matrix(true, pred, **kwargs), saved["confusion_true_by_predicted"]
            )
            np.testing.assert_allclose(
                cohen_kappa_score(true, pred, weights="quadratic", **kwargs),
                saved["quadratic_kappa"],
                atol=1e-14,
            )
            rank = {int(v): i for i, v in enumerate(LABELS)}
            np.testing.assert_allclose(
                mean_absolute_error([rank[v] for v in true], [rank[v] for v in pred]),
                saved["ordinal_mae"],
            )
            if arm in {"combined", "augmented"}:
                primary_preds[arm] = pred
            checked += len(rows)
        check_interval(
            groups,
            true,
            [primary_preds["combined"], primary_preds["augmented"]],
            output["comparison"],
        )
    if checked != len(records):
        raise ValueError("Extra prediction rows")
    hashes = {name: digest(actual / name) for name in ARTIFACTS}
    if replay and any(digest(replay / name) != v for name, v in hashes.items()):
        raise ValueError("Fresh replay mismatch")
    return {
        "verified_prediction_rows": checked,
        "all_reported_point_metrics_recomputed": True,
        "all_paired_intervals_recomputed": True,
        "fresh_replay_byte_equal": bool(replay),
        "sha256": hashes,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--actual", required=True, type=Path)
    cli.add_argument("--replay", type=Path)
    a = cli.parse_args()
    print(json.dumps(check(a.archive, a.actual, a.replay), sort_keys=True, indent=2))
