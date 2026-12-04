"""Matched learners, fixed four-rank metrics, and paired configuration resampling."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from design import LABELS, SEED

LEAVES = (1, 4)
N_BOOT = 9999
N_PERM = 999


def confusion(y, pred):
    return np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)


def macro(cm):
    diag = cm.diagonal(axis1=-2, axis2=-1)
    den = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(2.0 * diag, den, out=np.zeros_like(diag, dtype=float), where=den > 0).mean(
        axis=-1
    )


def metrics(y, pred):
    cm = confusion(y, pred)
    counts = cm.sum(axis=1)
    recall = [int(n) / int(d) if d else None for n, d in zip(cm.diagonal(), counts, strict=True)]
    weights = (np.arange(4)[:, None] - np.arange(4)[None, :]) ** 2
    obs = np.sum(weights * cm)
    exp = np.sum(weights * np.outer(counts, cm.sum(axis=0))) / len(y)
    return {
        "macro_f1": float(macro(cm)),
        "ordinal_mae": float(np.abs(y - pred).mean()),
        "quadratic_kappa": float(1 - obs / exp) if exp else None,
        "recall_order_100_90_80_73": recall,
        "confusion_true_by_predicted": cm.tolist(),
    }


def train_model(x, y, train, leaf):
    model = ExtraTreesClassifier(
        n_estimators=128,
        min_samples_leaf=leaf,
        max_features="sqrt",
        class_weight="balanced",
        random_state=SEED,
        n_jobs=1,
    )
    return model.fit(x[train], y[train])


def fit_arm(x, y, train, test, cv):
    candidates = []
    for leaf in LEAVES:
        scores = []
        for tr, va in cv:
            pred = train_model(x, y, tr, leaf).predict(x[va])
            scores.append(float(macro(confusion(y[va], pred))))
        candidates.append(
            {"min_leaf": leaf, "fold_macro_f1": scores, "mean": float(np.mean(scores))}
        )
    winner = max(candidates, key=lambda c: c["mean"])["min_leaf"]
    pred = train_model(x, y, train, winner).predict(x[test])
    return pred, {"features": x.shape[1], "cv": candidates, "selected_leaf": winner}


def decision(delta, low, high):
    if delta >= 0.02 and low > 0:
        return "supported"
    if high < 0:
        return "evidence_against"
    if high < 0.02:
        return "not_supported"
    return "inconclusive"


def paired(y, pred_a, pred_b, group):
    ids, idx = np.unique(group, return_index=True)
    ranks = y[idx]
    if any(len(set(y[group == i])) != 1 for i in ids):
        raise ValueError("A group has multiple valve states")
    cms = np.array(
        [[confusion(y[group == g], p[group == g]) for g in ids] for p in (pred_a, pred_b)]
    )
    rng = np.random.default_rng(SEED)
    picked = []
    for rank in range(4):
        eligible = np.flatnonzero(ranks == rank)
        if len(eligible) < 4:
            raise ValueError("Insufficient group support for the registered interval")
        picked.append(rng.choice(eligible, (N_BOOT, len(eligible)), replace=True))
    samples = np.concatenate(picked, axis=1)
    a, b = [macro(m[samples].sum(axis=1)) for m in cms]
    delta = float(macro(cms[1].sum(axis=0)) - macro(cms[0].sum(axis=0)))
    low, high = np.quantile(b - a, [0.025, 0.975], method="linear")
    return {
        "delta": delta,
        "ci95": [float(low), float(high)],
        "bootstrap_draws": N_BOOT,
        "classification": decision(delta, low, high),
    }


def permuted_labels(y, group, rows, rng):
    ids, idx, inv = np.unique(group[rows], return_index=True, return_inverse=True)
    return rng.permutation(y[rows[idx]])[inv]


def perm_control(y, group, rows, predictions):
    rng = np.random.default_rng(SEED + 1)
    null = []
    for _ in range(N_PERM):
        fake = permuted_labels(y, group, rows, rng)
        null.append([macro(confusion(fake, p)) for p in predictions])
    null = np.asarray(null)
    observed = [macro(confusion(y[rows], p)) for p in predictions]
    result = []
    for col, obs in zip(null.T, observed, strict=True):
        result.append(
            {
                "null_median": float(np.median(col)),
                "null_95_range": np.quantile(col, [0.025, 0.975]).tolist(),
                "p_ge_observed": float((1 + np.sum(col >= obs)) / (len(null) + 1)),
            }
        )
    return {"draws": N_PERM, "combined": result[0], "augmented": result[1]}
