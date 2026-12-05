"""DRR-EXT-HYD-002 retrospective stable-only robustness analysis."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from prepare import REFERENCE
from design import LABELS, SEED, group_info, write_json
from features import FAMILIES, select
from inference import N_BOOT, confusion, fit_arm, macro, perm_control, permuted_labels
from run import guard

EXTRA = ("combined_depth", "combined_rooting", "depth_composite", "depth_components")
PAIRS = (
    ("combined", "augmented"),
    ("combined", "combined_depth"),
    ("combined", "combined_rooting"),
    ("combined_rooting", "augmented"),
    ("combined_depth", "augmented"),
    ("combined", "depth"),
    ("depth", "drr"),
    ("depth_components", "depth"),
    ("depth_composite", "depth"),
)


def columns(keys, arm, virtual):
    if arm in ("combined_depth", "combined_rooting"):
        return np.union1d(
            select(keys, "combined", virtual), select(keys, arm.split("_")[1], virtual)
        )
    if arm in ("depth_composite", "depth_components"):
        return [
            i
            for i in select(keys, "depth", virtual)
            if (keys[i][2] == "composite") == (arm == "depth_composite")
        ]
    return select(keys, arm, virtual)


def roles(manifest, stable, split):
    def rows(column, role):
        return np.flatnonzero(stable & (manifest[column] == role))

    outer = rows(split, "train"), rows(split, "test")
    cv = []
    for i in range(1, 5):
        column = f"{split}_cv{i}"
        cv.append((rows(column, "train"), rows(column, "validation")))
    return outer, cv


def summarize(y, groups, predictions):
    ids, first, inv = np.unique(groups, return_index=True, return_inverse=True)
    ranks = y[first]
    if not np.array_equal(ranks[inv], y):
        raise ValueError("Mixed target within a configuration")
    rng = np.random.default_rng(SEED)
    weights = np.zeros((N_BOOT, len(ids)), dtype=int)
    for rank in range(4):
        eligible = np.flatnonzero(ranks == rank)
        if len(eligible) < 4:
            raise ValueError("Insufficient configuration support")
        draws = rng.choice(eligible, (N_BOOT, len(eligible)))
        np.add.at(weights, (np.arange(N_BOOT)[:, None], draws), 1)
    arms = {}
    pairs = {}
    for weighting in ("cycle", "configuration"):
        scores = {}
        arms[weighting] = {}
        for arm, pred in predictions.items():
            cms = np.array([confusion(y[inv == i], pred[inv == i]) for i in range(len(ids))])
            if weighting == "configuration":
                cms = cms / cms.sum(axis=(1, 2), keepdims=True)
            total = cms.sum(axis=0)
            point = float(macro(total))
            bootstrap = macro((weights @ cms.reshape(len(ids), 16)).reshape(-1, 4, 4))
            omitted = macro(total - cms)
            scores[arm] = point, bootstrap, omitted
            arms[weighting][arm] = {
                "macro_f1": point,
                "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                "sensitivity_100_90_80_73": (total.diagonal() / total.sum(axis=1)).tolist(),
                "confusion": total.tolist(),
            }
        pairs[weighting] = {}
        for a, b in PAIRS:
            if a not in scores or b not in scores:
                continue
            delta, bootstrap, omitted = (v - u for u, v in zip(scores[a], scores[b], strict=True))
            pairs[weighting][f"{b}_minus_{a}"] = {
                "delta": delta,
                "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                "leave_one_out_delta_by_configuration_1based": dict(
                    zip(map(str, ids + 1), omitted.tolist(), strict=True)
                ),
            }
    return {"arms": arms, "comparisons": pairs}


def run(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    with np.load(cache) as data:
        p, keys, x = data["profile"], data["keys"].tolist(), data["matrix"]
        duplicates = json.loads(data["duplicates"].item())
    g, _, y = group_info(p)
    stable = p[:, 4] == 0
    if stable.sum() != 1449 or set(p[~stable, 1]) != {100} or len(np.unique(g[stable])) != 144:
        raise ValueError("Unexpected stability composition")
    manifest = np.genfromtxt(
        REFERENCE / "split.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    if not np.array_equal(manifest["cycle_1based"], np.arange(len(y)) + 1) or not np.array_equal(
        manifest["configuration_1based"], g + 1
    ):
        raise ValueError("Manifest row identity mismatch")
    audit, results, tuning, rows = {"duplicates": duplicates}, {}, {}, []
    for case in ("primary", "virtual", "chronological", "shuffled_refit"):
        split = "chronological" if case == "chronological" else "primary"
        (tr, te), cv = roles(manifest, stable, split)
        audit[case] = {
            "outer": guard(tr, te, g, duplicates["near_pairs"]),
            "inner": [guard(a, b, g, duplicates["near_pairs"]) for a, b in cv],
            "excluded_stable": int(stable.sum()) - len(tr) - len(te),
            "test_counts_100_90_80_73": np.bincount(y[te], minlength=4).tolist(),
        }
        target = y.copy()
        if case == "shuffled_refit":
            rng = np.random.default_rng(SEED + 2)
            for part in (tr, te):
                target[part] = permuted_labels(y, g, part, rng)
        predictions, tuning[case] = {}, {}
        arms = (*FAMILIES, *EXTRA) if case == "primary" else ("combined", "augmented")
        for arm in arms:
            cols = columns(keys, arm, case == "virtual")
            pred, tuning[case][arm] = fit_arm(x[:, cols], target, tr, te, cv)
            predictions[arm] = pred
            rows.extend(
                (case, arm, i + 1, g[i] + 1, LABELS[target[i]], LABELS[v])
                for i, v in zip(te, pred, strict=True)
            )
        results[case] = summarize(target[te], g[te], predictions)
        if case == "primary":
            results[case]["permutation"] = perm_control(
                y, g, te, [predictions["combined"], predictions["augmented"]]
            )
        print(f"{case} complete", flush=True)
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "case",
                "arm",
                "cycle_1based",
                "configuration_1based",
                "target_valve",
                "predicted_valve",
            )
        )
        writer.writerows(rows)
    for name, obj in (("audit", audit), ("results", results), ("tuning", tuning)):
        write_json(out / f"{name}.json", obj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache, args.out)
