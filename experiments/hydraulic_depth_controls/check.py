"""Independently score saved predictions using the published split and source labels."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from study import HERE, LABELS, REFERENCE, verify_archive

LABELS_LIST = [int(label) for label in LABELS]


def check(archive, out):
    profile = verify_archive(archive)
    stable = profile[:, 4] == 0
    with (REFERENCE / "split.csv").open() as f:
        frozen = {int(r["cycle_1based"]): r for r in csv.DictReader(f)}
    original = defaultdict(dict)
    with (HERE.parent / "hydraulic_stable/expected/predictions.csv").open() as f:
        for r in csv.DictReader(f):
            if r["case"] == "primary":
                original[r["arm"]][int(r["cycle_1based"])] = int(r["predicted_valve"])
    rows = defaultdict(dict)
    with (out / "predictions.csv").open() as f:
        for r in csv.DictReader(f):
            split, label, i = r["split"], r["arm"], int(r["cycle_1based"])
            if split not in ("primary", "chronological") or i not in frozen:
                raise ValueError("Unknown split or cycle")
            pred, target = int(r["predicted_valve"]), int(r["target_valve"])
            g = int(r["configuration_1based"])
            if (
                i in rows[split, label]
                or frozen[i][split] != "test"
                or g != int(frozen[i]["configuration_1based"])
                or not stable[i - 1]
                or target != profile[i - 1, 1]
                or pred not in LABELS_LIST
            ):
                raise ValueError(f"Invalid prediction: {r}")
            rows[split, label][i] = target, pred, g
    expected = json.loads((out / "results.json").read_text())
    tuning = json.loads((out / "tuning.json").read_text())
    if set(rows) != {(s, a) for s in expected for a in expected[s]["cycle"]["arms"]}:
        raise ValueError("Prediction/result arm mismatch")
    for (split, label), preds in rows.items():
        if set(preds) != {i for i, r in frozen.items() if stable[i - 1] and r[split] == "test"}:
            raise ValueError("Incomplete prediction arm")
        target, pred, groups = map(list, zip(*preds.values()))
        group_count = Counter(groups)
        for weighting in ("cycle", "configuration"):
            weights = [1 / group_count[g] for g in groups] if weighting == "configuration" else None
            result = expected[split][weighting]["arms"][label]
            score = f1_score(
                target, pred, labels=LABELS_LIST, average="macro", sample_weight=weights
            )
            cm = confusion_matrix(target, pred, labels=LABELS_LIST, sample_weight=weights)
            np.testing.assert_allclose(score, result["macro_f1"], atol=1e-13, rtol=0)
            np.testing.assert_allclose(cm, result["confusion"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(cm.diagonal() / cm.sum(axis=1), result["recall_rank_order"])
        trial = tuning[split][label]
        if trial["selected"] != max(trial["trials"], key=lambda t: t["mean"])["parameter"]:
            raise ValueError("Invalid tuning selection")
    for new, old in (("conventional", "combined"), ("augmented", "augmented"), ("depth", "depth")):
        pred = rows["primary", f"{new}/trees/sqrt"]
        if {i: row[1] for i, row in pred.items()} != original[old]:
            raise ValueError(f"Historical reference differs: {old}")
    for split in expected:
        for weighting in expected[split].values():
            for tag, result in weighting["contrasts"].items():
                right, left = tag.split(" minus ")
                arms = weighting["arms"]
                np.testing.assert_allclose(
                    arms[right]["macro_f1"] - arms[left]["macro_f1"], result["delta"], atol=1e-13
                )
    print(
        f"Rescored {sum(map(len, rows.values())):,} predictions across {len(rows)} split-arms, "
        "including exact agreement with all 840 historical reference predictions."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.archive, args.out)
