"""Verify the archive, audit duplicates and extract the reference cycle-local matrix."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

REFERENCE = Path(__file__).resolve().parents[1] / "hydraulic_holdout"
sys.path.insert(0, str(REFERENCE))
from design import digest, manifest, verify_archive
from features import duplicate_pairs, features, load_signals


def prepare(archive, cache):
    profile = verify_archive(archive)
    split = REFERENCE / "split.csv"
    lock = json.loads((REFERENCE / "freeze.json").read_text())
    if digest(split) != lock["files_from_repo_root"]["experiments/hydraulic_holdout/split.csv"]:
        raise ValueError("Manifest digest mismatch")
    if manifest(profile).encode() != split.read_bytes():
        raise ValueError("Manifest regeneration mismatch")
    raw = load_signals(archive)
    duplicates = duplicate_pairs(raw)
    keys, matrix = features(raw)
    expected = json.loads((REFERENCE / "expected/features.json").read_text())
    checksum = hashlib.sha256(matrix.astype("<f8", copy=False).tobytes()).hexdigest()
    if checksum != expected["matrix_sha256_le_float64"] or keys != list(
        map(tuple, expected["columns"])
    ):
        raise ValueError("Feature replay differs from PR #108")
    np.savez(cache, matrix=matrix, keys=keys, profile=profile, duplicates=json.dumps(duplicates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        prepare(args.archive, args.cache)
