"""Retrospective hydraulic feature and learner controls (not independent validation)."""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from spectral import extract

HERE = Path(__file__).resolve().parent
STABLE = HERE.parent / "hydraulic_stable"
sys.path.insert(0, str(STABLE))

from benchmark import roles
from prepare import REFERENCE
from design import (
    LABELS,
    PHYSICAL,
    RATES,
    SEED,
    digest,
    group_info,
    manifest,
    verify_archive,
    write_json,
)
from features import duplicate_pairs, features, load_signals, select
from inference import N_BOOT, confusion, macro
from run import guard

PRIMARY = (
    "conventional",
    "conventional70",
    "augmented",
    "depth",
    "spectral_plus",
    "spectral70",
    "shape70",
)
BUDGETS = (8, 14, 17)
ET_CHOICES = (1, 4)
LEARNERS = {"logistic": (0.1, 1.0), "rbf": (1.0, 10.0)}
COMPONENTS = (
    "spectral_concentration",
    "temporal_persistence",
    "phase_coherence",
    "amplitude_stability",
)


def matrix_digest(matrix):
    return hashlib.sha256(matrix.astype("<f8", copy=False).tobytes()).hexdigest()


def verify_lock():
    reference = json.loads((HERE / "reference.json").read_text())
    for relative, expected in reference["files"].items():
        if digest(HERE.parents[1] / relative) != expected:
            raise ValueError(f"Reference differs from the PR #110 snapshot: {relative}")
    runtime = json.loads((REFERENCE / "freeze.json").read_text())
    packages = {name: version(name) for name in runtime["package_versions"]}
    if packages != runtime["package_versions"] or sys.version.split()[0] != runtime["python"]:
        raise ValueError("Use reference CPython and the pinned scientific requirements")


def prepare(archive, cache):
    verify_lock()
    profile = verify_archive(archive)
    if manifest(profile).encode() != (REFERENCE / "split.csv").read_bytes():
        raise ValueError("Regenerated split differs from frozen manifest")
    raw = load_signals(archive)
    duplicates = duplicate_pairs(raw)
    keys, matrix = features(raw)
    extended_keys, extended = extract(raw, RATES, PHYSICAL)
    np.savez(
        cache,
        profile=profile,
        keys=keys,
        matrix=matrix,
        duplicates=json.dumps(duplicates),
        extended_keys=extended_keys,
        extended=extended,
        archive_sha256=digest(archive),
    )
    print("Verified archive and extracted cycle-local features.", flush=True)


def ranked_columns(x, y, train, limit):
    """One-way class-separation scores, using training rows only; ties by original column order."""
    if not 0 < limit <= x.shape[1]:
        raise ValueError("Invalid selected dimensionality")
    a, labels = x[train], y[train]
    mean = a.mean(axis=0)
    parts = [a[labels == label] for label in range(4)]
    if any(len(p) < 2 for p in parts):
        raise ValueError("Insufficient examples for feature ranking")
    centers = [p.mean(axis=0) for p in parts]
    total = np.square(a - mean).sum(axis=0)
    between = sum(len(p) * np.square(center - mean) for p, center in zip(parts, centers))
    # Between / total ranks the same as the ANOVA F statistic on nonconstant
    # columns and is bounded; the scale-dependent roundoff guard rejects constants.
    eps = np.finfo(a.dtype).eps * np.max(np.abs(a), axis=0)
    variable = np.ptp(a, axis=0) > 8 * eps
    if variable.sum() < limit:
        raise ValueError("Too few nonconstant training columns")
    scores = np.divide(between, total, out=np.full_like(total, -1.0), where=variable & (total > 0))
    return np.sort(np.argsort(-scores, kind="stable")[:limit])


def fit(x, y, train, evaluate, selected, learner, budget, parameter):
    train_x, eval_x = x[np.ix_(train, selected)], x[np.ix_(evaluate, selected)]
    if learner == "trees":
        model = ExtraTreesClassifier(
            n_estimators=128,
            min_samples_leaf=parameter,
            max_features=budget,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=1,
        )
    else:
        scaling = StandardScaler().fit(train_x)
        train_x, eval_x = scaling.transform(train_x), scaling.transform(eval_x)
        if learner == "logistic":
            model = LogisticRegression(C=parameter, class_weight="balanced", max_iter=3000)
        else:
            model = SVC(C=parameter, gamma="scale", class_weight="balanced")
    return model.fit(train_x, y[train]).predict(eval_x)


def fit_case(spec, data, target, partitions):
    arm, learner, budget = spec
    x, keys, limit = data[arm]
    (tr, te), cv = partitions

    def choose(train):
        return ranked_columns(x, target, train, limit) if limit else np.arange(x.shape[1])

    choices = ET_CHOICES if learner == "trees" else LEARNERS[learner]
    selections = [choose(a) for a, _ in cv]
    trials = []
    for candidate in choices:
        scores = [
            float(
                macro(confusion(target[b], fit(x, target, a, b, cols, learner, budget, candidate)))
            )
            for (a, b), cols in zip(cv, selections)
        ]
        trials.append(dict(parameter=candidate, fold_macro_f1=scores, mean=float(np.mean(scores))))
    winner = max(trials, key=lambda t: t["mean"])["parameter"]
    selected = choose(tr)
    pred = fit(x, target, tr, te, selected, learner, budget, winner)
    return pred, {
        "features": len(selected),
        "available_features": len(keys),
        "trials": trials,
        "selected": winner,
        "outer_selected_indices": selected.tolist() if limit else None,
        "inner_selected_indices": [cols.tolist() for cols in selections] if limit else None,
        "nominal_candidates": (int(np.sqrt(len(selected))) if budget == "sqrt" else budget),
    }


def prepare_arms(keys, matrix):
    def base(name):
        return select(keys, name, False)

    def arm(indices, limit=None):
        return matrix[:, indices], [keys[i] for i in indices], limit

    classic = base("combined")
    d = base("depth")
    spectral = np.r_[base("spectral"), [i for i, k in enumerate(keys) if k[0] == "spectral_plus"]]
    shape = np.r_[classic, [i for i, k in enumerate(keys) if k[0] == "cycle_shape"]]
    arms = {
        "conventional": arm(classic),
        "conventional70": arm(classic, 70),
        "augmented": arm(base("augmented")),
        "depth": arm(d),
        "spectral_plus": arm(spectral),
        "spectral70": arm(spectral, 70),
        "shape70": arm(shape, 70),
        "composite_only": arm([i for i in d if keys[i][2] == "composite"]),
        "components_only": arm([i for i in d if keys[i][2] in COMPONENTS]),
    }
    for component in COMPONENTS:
        # Drop the composite too; otherwise it retains information about the omitted component.
        arms[f"without_{component}"] = arm(
            [i for i in d if keys[i][2] in set(COMPONENTS) - {component}]
        )
    for name, predicate in (
        ("pressure_depth", lambda s: s.startswith("PS")),
        ("flow_depth", lambda s: s.startswith("FS")),
        ("other_depth", lambda s: not s.startswith(("PS", "FS"))),
        ("without_pressure_depth", lambda s: not s.startswith("PS")),
    ):
        arms[name] = arm([i for i in d if predicate(keys[i][1])])
    return arms


def suite(split, arms):
    if split == "chronological":
        return [
            (a, learner, 8 if learner == "trees" else None)
            for a in PRIMARY
            for learner in ("trees", "rbf")
        ]
    return (
        [(a, "trees", "sqrt") for a in ("conventional", "augmented", "depth")]
        + [(a, "trees", budget) for a in PRIMARY for budget in BUDGETS]
        + [(a, learner, None) for a in PRIMARY for learner in LEARNERS]
        + [(a, "trees", 8) for a in arms if a not in PRIMARY]
    )


def key(spec):
    arm, learner, budget = spec
    return f"{arm}/{learner}/{budget if budget is not None else 'all'}"


def summarize(y, group, predictions, contrasts):
    ids, first, inv = np.unique(group, return_index=True, return_inverse=True)
    labels = y[first]
    if not np.array_equal(labels[inv], y):
        raise ValueError("Mixed target within a configuration")
    rng = np.random.default_rng(SEED)
    w = np.zeros((N_BOOT, len(ids)), dtype=int)
    for label in range(4):
        eligible = np.flatnonzero(labels == label)
        if len(eligible) < 4:
            raise ValueError("Insufficient configuration support")
        draws = rng.choice(eligible, (N_BOOT, len(eligible)))
        np.add.at(w, (np.arange(N_BOOT)[:, None], draws), 1)
    all_metrics = {}
    for by_group in (False, True):
        scores = {}
        metrics, comparisons = {}, {}
        for label, pred in predictions.items():
            cm = np.array([confusion(y[inv == i], pred[inv == i]) for i in range(len(ids))])
            if by_group:
                cm = cm / cm.sum(axis=(1, 2), keepdims=True)
            total = cm.sum(axis=0)
            scores[label] = float(macro(total)), macro(
                (w @ cm.reshape(len(ids), 16)).reshape(-1, 4, 4)
            )
            metrics[label] = {
                "macro_f1": scores[label][0],
                "ci95": np.quantile(scores[label][1], [0.025, 0.975]).tolist(),
                "recall_rank_order": (total.diagonal() / total.sum(axis=1)).tolist(),
                "confusion": total.tolist(),
            }
        for left, right in contrasts:
            a, b = scores[left], scores[right]
            comparisons[f"{right} minus {left}"] = {
                "delta": b[0] - a[0],
                "ci95": np.quantile(b[1] - a[1], [0.025, 0.975]).tolist(),
            }
        all_metrics["configuration" if by_group else "cycle"] = {
            "arms": metrics,
            "contrasts": comparisons,
        }
    return all_metrics


def load_verified_cache(archive, cache):
    verify_lock()
    profile = verify_archive(archive)
    manifest_file = REFERENCE / "split.csv"
    if manifest(profile).encode() != manifest_file.read_bytes():
        raise ValueError("Regenerated split differs from frozen manifest")
    with np.load(cache, allow_pickle=False) as z:
        p, keys, x = z["profile"], z["keys"].tolist(), z["matrix"]
        ext_keys, ext = z["extended_keys"].tolist(), z["extended"]
        duplicates = json.loads(z["duplicates"].item())
        archive_sha256 = z["archive_sha256"].item()
    exp = json.loads((REFERENCE / "expected/features.json").read_text())
    if (
        archive_sha256 != digest(archive)
        or not np.array_equal(p, profile)
        or matrix_digest(x) != exp["matrix_sha256_le_float64"]
        or keys != exp["columns"]
    ):
        raise ValueError("Cache does not reproduce reference inputs")
    if ext.shape != (len(profile), len(ext_keys)) or not np.isfinite(ext).all():
        raise ValueError("Invalid extension matrix")
    raw = load_signals(archive)
    derived_keys, derived = extract(raw, RATES, PHYSICAL)
    if (
        ext_keys != list(map(list, derived_keys))
        or not np.array_equal(ext, derived)
        or duplicates != json.loads(json.dumps(duplicate_pairs(raw)))
    ):
        raise ValueError("Cache extension or duplicate audit does not match the source archive")
    return (
        profile,
        np.column_stack([x, ext]),
        keys + ext_keys,
        duplicates,
        {
            "source_sha256": archive_sha256,
            "split_sha256": digest(manifest_file),
            "reference_matrix_sha256": matrix_digest(x),
            "extension_matrix_sha256": matrix_digest(ext),
        },
    )


def run(archive, cache, out, jobs):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    p, x, keys, duplicates, audit = load_verified_cache(archive, cache)
    g, _, y = group_info(p)
    stable = p[:, 4] == 0
    if stable.sum() != 1449 or set(p[~stable, 1]) != {100} or len(np.unique(g[stable])) != 144:
        raise ValueError("Unexpected stability composition")
    frozen = np.genfromtxt(
        REFERENCE / "split.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    if not np.array_equal(frozen["cycle_1based"], np.arange(len(y)) + 1) or not np.array_equal(
        frozen["configuration_1based"], g + 1
    ):
        raise ValueError("Frozen row identity mismatch")
    arms = prepare_arms(keys, x)
    audit["duplicates"] = duplicates
    audit["arm_columns"] = {arm: cols for arm, (_, cols, _) in arms.items()}
    rows, results, tuning = [], {}, {}
    for split in ("primary", "chronological"):
        partitions = roles(frozen, stable, split)
        (tr, te), cv = partitions
        if any(not set(np.r_[a, b]) <= set(tr) for a, b in cv):
            raise ValueError("Inner fold escaped outer training")
        if not (stable[tr].all() and stable[te].all()):
            raise ValueError("Transient rows reached modeling")
        audit[split] = {
            "outer": guard(tr, te, g, duplicates["near_pairs"]),
            "inner": [guard(a, b, g, duplicates["near_pairs"]) for a, b in cv],
            "excluded_stable_cycles": int(stable.sum() - len(tr) - len(te)),
        }
        specs = suite(split, arms)
        comparisons = [
            (key(("depth", learner, budget)), key((arm, learner, budget)))
            for arm, learner, budget in specs
            if arm != "depth"
        ]
        if split == "primary":
            comparisons.extend(
                (key((arm, "trees", 8)), key((arm, "trees", budget)))
                for arm in PRIMARY
                for budget in (14, 17)
            )
        predictions, tuning[split] = {}, {}
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            fitted = executor.map(
                partial(fit_case, data=arms, target=y, partitions=partitions), specs
            )
            for s, (pred, tuned) in zip(specs, fitted):
                label = key(s)
                predictions[label], tuning[split][label] = pred, tuned
                rows.extend(
                    (split, label, i + 1, g[i] + 1, LABELS[y[i]], LABELS[v])
                    for i, v in zip(te, pred, strict=True)
                )
                print(f"{split} {label}: {float(macro(confusion(y[te], pred))):.4f}", flush=True)
        results[split] = summarize(y[te], g[te], predictions, comparisons)
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "split",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Concurrent arms; each model runs single-threaded"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if not args.cache.exists():
            prepare(args.archive, args.cache)
        run(args.archive, args.cache, args.out, args.jobs)


if __name__ == "__main__":
    main()
