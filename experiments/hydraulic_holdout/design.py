"""Metadata-only partition construction and archive integrity checks."""

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "11294d8f839320626e6d0663f84a219aec5f610e"
SEED = 20261204
LABELS = np.array([100, 90, 80, 73])
RATES = {
    **dict.fromkeys(("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1"), 100),
    **dict.fromkeys(("FS1", "FS2"), 10),
    **dict.fromkeys(("TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"), 1),
}
VIRTUAL = {"CE", "CP", "SE"}
PHYSICAL = [name for name in RATES if name not in VIRTUAL]
CANONICAL = (
    "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
)
LEGACY = "https://archive.ics.uci.edu/ml/machine-learning-databases/00447/data.zip"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def member_digests(path):
    with zipfile.ZipFile(path) as z:
        expected = {name + ".txt" for name in RATES} | {
            "profile.txt",
            "documentation.txt",
            "description.txt",
        }
        if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
            raise ValueError("Unexpected archive inventory")
        result = {}
        for name in sorted(z.namelist()):
            with z.open(name) as f:
                result[name] = hashlib.file_digest(f, "sha256").hexdigest()
        return result


def verify_archive(path):
    record = json.loads((HERE / "provenance.json").read_text())
    if (
        digest(path) != record["canonical_sha256"]
        or member_digests(path) != record["members_sha256"]
    ):
        raise ValueError("Dataset integrity check failed")
    with zipfile.ZipFile(path) as z:
        p = np.loadtxt(z.open("profile.txt"), delimiter="\t")
    allowed = [[3, 20, 100], LABELS, [0, 1, 2], [90, 100, 115, 130], [0, 1]]
    if p.shape != (2205, 5) or any(not np.isin(p[:, i], a).all() for i, a in enumerate(allowed)):
        raise ValueError("Unexpected profile schema or values")
    return p.astype(int)


def group_info(p):
    configs, group = np.unique(p[:, :4], axis=0, return_inverse=True)
    # Group by the four physical settings even if stability or time changes.
    run = np.cumsum(np.r_[True, np.any(np.diff(p[:, :4], axis=0), axis=1)]) - 1
    y = np.array([np.flatnonzero(LABELS == val)[0] for val in p[:, 1]])
    return group, run, y


def purge(train, test):
    # One complete cycle on either side of any validation/test record.
    return train[~np.isin(train, np.r_[test - 1, test, test + 1])]


def partitions(p):
    g, run, y = group_info(p)
    rng = np.random.default_rng(SEED)
    selected = []
    for rank in range(4):
        ids, counts = np.unique(g[y == rank], return_counts=True)
        n = round(0.2 * len(ids))
        best_gap = float("inf")
        for _ in range(1024):
            pick = rng.choice(len(ids), n, replace=False)
            gap = abs(counts[pick].sum() - 0.2 * counts.sum())
            if gap < best_gap:
                best_gap, best = gap, ids[pick]
        selected.extend(best)
    h = np.flatnonzero(np.isin(g, selected))
    d = purge(np.flatnonzero(~np.isin(g, selected)), h)
    changes = np.flatnonzero(np.diff(run)) + 1
    cut = changes[np.argmin(abs(changes - 0.8 * len(p)))]
    tail = np.arange(cut, len(p))
    past = np.flatnonzero((np.arange(len(p)) < cut) & ~np.isin(g, g[tail]))
    return {"primary": (d, h), "chronological": (purge(past, tail), tail)}


def folds(train, group, y):
    ids, first = np.unique(group[train], return_index=True)
    labels = y[train[first]]
    if min(np.bincount(labels, minlength=4)) < 4:
        return []
    cv = StratifiedKFold(4, shuffle=True, random_state=SEED)
    result = []
    for a, b in cv.split(ids, labels):
        tr = train[np.isin(group[train], ids[a])]
        va = train[np.isin(group[train], ids[b])]
        result.append((purge(tr, va), va))
    return result


def manifest(p):
    g, run, y = group_info(p)
    rows = np.arange(len(y))
    entries = {"cycle_1based": rows + 1, "run_1based": run + 1, "configuration_1based": g + 1}
    for name, (train, test) in partitions(p).items():
        entries[name] = np.select(
            [np.isin(rows, train), np.isin(rows, test)], ["train", "test"], "excluded"
        )
        for i, (tr, va) in enumerate(folds(train, g, y), 1):
            entries[f"{name}_cv{i}"] = np.select(
                [np.isin(rows, tr), np.isin(rows, va)], ["train", "validation"], "excluded"
            )
    f = io.StringIO(newline="")
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(entries)
    writer.writerows(zip(*entries.values(), strict=True))
    return f.getvalue()
