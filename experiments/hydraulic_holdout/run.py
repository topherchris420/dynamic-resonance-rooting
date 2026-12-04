"""Replay DRR-EXT-HYD-001 from a frozen archive and preregistration in an empty output directory."""

import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from design import (
    HERE,
    LABELS,
    ROOT,
    SEED,
    digest,
    folds,
    group_info,
    manifest,
    partitions,
    verify_archive,
    write_json,
)
from features import FAMILIES, duplicate_pairs, features, load_signals, select
from inference import fit_arm, metrics, paired, perm_control, permuted_labels


def verify_lock():
    lock = json.loads((HERE / "freeze.json").read_text())
    for rel, expected in lock["files_from_repo_root"].items():
        if digest(ROOT / rel) != expected:
            raise ValueError(f"Frozen file differs: {rel}")
    versions = {
        p: version(p)
        for p in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "pandas")
    }
    if versions != lock["package_versions"] or sys.version.split()[0] != lock["python"]:
        raise ValueError("Registered Python environment differs; use requirements.lock")
    return lock


def guard(tr, te, g, near):
    if not len(tr) or not len(te) or np.intersect1d(g[tr], g[te]).size:
        raise ValueError("Empty or overlapping configuration partition")
    if np.intersect1d(tr, np.concatenate([te - 1, te, te + 1])).size:
        raise ValueError("Temporal embargo violation")
    left, right = set(tr), set(te)
    if any((a in left and b in right) or (b in left and a in right) for a, b in near):
        raise ValueError("Cross-partition waveform duplicate")
    return {
        "train_cycles": len(tr),
        "test_cycles": len(te),
        "train_groups": len(set(g[tr])),
        "test_groups": len(set(g[te])),
        "configuration_overlap": 0,
        "duplicate_overlap": 0,
        "adjacent_cycle_overlap": 0,
    }


def run(archive, out):
    verify_lock()
    p = verify_archive(archive)
    if manifest(p).encode() != (HERE / "split.csv").read_bytes():
        raise ValueError("Regenerated split differs from frozen manifest")
    if out.exists() and any(out.iterdir()):
        raise ValueError("A fresh output directory is required")
    out.mkdir(parents=True, exist_ok=True)
    g, block, y = group_info(p)
    splits = partitions(p)
    raw = load_signals(archive)
    dup = duplicate_pairs(raw)
    audit = {
        "all_cycles": len(p),
        "all_configurations": len(set(g)),
        "all_runs": len(set(block)),
        "duplicate_audit_zero_based": dup,
        "partitions": {},
    }
    for name, (tr, te) in splits.items():
        audit["partitions"][name] = {
            "outer": guard(tr, te, g, dup["near_pairs"]),
            "inner": [guard(a, b, g, dup["near_pairs"]) for a, b in folds(tr, g, y)],
            "holdout_runs": len(set(block[te])),
            "excluded_cycles": len(p) - len(tr) - len(te),
            "holdout_cycles_by_rank": np.bincount(y[te], minlength=4).tolist(),
            "holdout_groups_by_rank": [len(set(g[te][y[te] == i])) for i in range(4)],
        }
    write_json(out / "audit.json", audit)
    print("Data, split and duplicate gates passed; extracting cycle-local features.", flush=True)
    keys, x = features(raw)
    del raw
    write_json(
        out / "features.json",
        {
            "columns": keys,
            "matrix_sha256_le_float64": hashlib.sha256(
                x.astype("<f8", copy=False).tobytes()
            ).hexdigest(),
        },
    )
    results, tuning, rows = {}, {}, []
    for case, split, virtual, shuffled in [
        ("primary", "primary", False, False),
        ("virtual", "primary", True, False),
        ("chronological", "chronological", False, False),
        ("shuffled_refit", "primary", False, True),
    ]:
        tr, te = splits[split]
        cv = folds(tr, g, y)
        if not cv or min(len(set(g[te][y[te] == i])) for i in range(4)) < 4:
            results[case] = {
                "classification": "inconclusive",
                "reason": "insufficient configurations",
            }
            continue
        target = y.copy()
        if shuffled:
            rng = np.random.default_rng(SEED + 2)
            for part in (tr, te):
                target[part] = permuted_labels(y, g, part, rng)
        preds = {}
        tuning[case], results[case] = {}, {"arms": {}}
        for arm in (FAMILIES if case == "primary" else ("combined", "augmented")):
            cols = select(keys, arm, virtual)
            pred, selection = fit_arm(x[:, cols], target, tr, te, cv)
            preds[arm] = pred
            tuning[case][arm] = selection
            results[case]["arms"][arm] = metrics(target[te], pred)
            rows.extend(
                (case, arm, int(i) + 1, int(g[i]) + 1, int(LABELS[target[i]]), int(LABELS[yhat]))
                for i, yhat in zip(te, pred, strict=True)
            )
        results[case]["comparison"] = paired(
            target[te], preds["combined"], preds["augmented"], g[te]
        )
        if case == "primary":
            results[case]["permutation"] = perm_control(
                y, g, te, [preds["combined"], preds["augmented"]]
            )
        print(f"{case} completed", flush=True)
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "arm",
                "cycle_1based",
                "configuration_1based",
                "target_valve",
                "predicted_valve",
            ]
        )
        writer.writerows(rows)
    write_json(out / "tuning.json", tuning)
    write_json(out / "results.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.archive, args.out)
