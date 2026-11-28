"""Prepare held-out robot sensor episodes, without task labels.

Source: Lopes & Camarinha-Matos, Robot Execution Failures (UCI),
https://doi.org/10.24432/C5M89N, CC BY 4.0. Read the five original
lp*.data files. Verify hashes before parsing; no network at runtime.
Usage: python scripts/prepare-robot-observations.py <raw-dir> <new-fixture> <new-baseline>
"""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

EXPECTED = {
    1: (88, "e146de5aeaffd864f0e57ce2fe0b58e98582c3e808e6c0e8deb9b25a54ef0cb5"),
    2: (47, "565096a67cc8b9e4cef299316b3ab769054215a6342636e208611eafa780f950"),
    3: (47, "38e5cb0b22477772a03edee82599591375790cb945cf1256ed0a4b516cc30e1a"),
    4: (117, "f0c901ead751ff3104d7e1aeb23165efb88270b219c1954c43bfff2344a7bb3c"),
    5: (164, "0f327415504dccec9509a84f6fa7aea9ebc28e5fa85f2f00933c90565d51108d"),
}


def parse(raw):
    episodes = []
    episode = None
    for line in raw.decode("ascii").splitlines():
        tokens = line.split()
        if not tokens:
            continue
        try:
            values = tuple(map(int, tokens))
        except ValueError:
            if episode is not None:
                if len(episode) != 15:
                    raise ValueError("invalid episode length")
                episodes.append(tuple(episode))
            episode = []
            continue
        if len(values) != 6 or episode is None:
            raise ValueError("invalid sensor row")
        episode.append(values)
    if episode is not None:
        if len(episode) != 15:
            raise ValueError("invalid final episode length")
        episodes.append(tuple(episode))
    return episodes


def identifier(episode):
    return hashlib.sha256(json.dumps(episode, separators=(",", ":")).encode()).hexdigest()


def transitions(episodes):
    return np.asarray([(x, y) for episode in episodes for x, y in zip(episode, episode[1:])], dtype=np.float64)


def polynomial(x, degree):
    columns = [np.ones(len(x))]
    for order in range(1, degree + 1):
        for indices in itertools.combinations_with_replacement(range(x.shape[1]), order):
            columns.append(np.prod(x[:, indices], axis=1))
    return np.column_stack(columns)


def controls(training, reserve):
    tx, ty = training[:, 0].astype(np.float64), training[:, 1].astype(np.float64)
    vx, vy = reserve[:, 0].astype(np.float64), reserve[:, 1].astype(np.float64)
    results = {}
    for degree in (1, 2, 3):
        design = polynomial(tx, degree)
        # Fixed ridge penalty, not tuned using the holdout. Bias unpenalized.
        penalty = np.eye(design.shape[1]) * 0.01
        penalty[0, 0] = 0.0
        weights = np.linalg.solve(design.T @ design + penalty, design.T @ ty)
        e = np.mean((polynomial(vx, degree) @ weights - vy)**2, axis=1)
        results[f"ridge-{degree}"] = {"mse": float(np.mean(e)), "cases": len(e),
                                       "features": design.shape[1]}
    e = np.mean((vx - vy)**2, axis=1)
    results["persistence"] = {"mse": float(np.mean(e)), "cases": len(e)}
    return results


def main():
    source, fixture, baseline = map(Path, sys.argv[1:])
    seen = set()
    groups = []
    excluded = []
    control_rows = []
    for i, (count, digest) in EXPECTED.items():
        name = f"lp{i}"
        raw = (source / f"{name}.data").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"source checksum mismatch: {name}")
        episodes = parse(raw)
        if len(episodes) != count:
            raise ValueError(f"source count mismatch: {name}")
        unique = []
        for episode in episodes:
            key = identifier(episode)
            if key in seen:
                continue
            seen.add(key)
            unique.append((key, episode))
        # LP3 describes the same motion recordings under different class
        # labels. Any exact duplicate across files is removed first.
        if i in (3, 5):
            excluded.append({"name": name, "original": count, "unique": len(unique),
                             "reason": "LP3 is an alternate labeling of LP2" if i == 3
                             else "LP5 has only one new episode after global deduplication"})
            continue
        unique.sort(key=lambda x: x[0])
        split = len(unique) * 3 // 4
        train, test = unique[:split], unique[split:]
        if len(train) < 16 or not test:
            raise ValueError("insufficient disjoint episodes")
        reserve = transitions([e for _, e in test])
        budgets = []
        for n in (4, 16):
            selected = train[:n]
            raw_train = transitions([e for _, e in selected])
            center = raw_train.reshape(-1, 6).mean(axis=0)
            scale = np.maximum(np.abs(raw_train.reshape(-1, 6) - center).max(axis=0), 1.0)
            training = ((raw_train - center) / scale).astype(np.float32)
            heldout = ((reserve - center) / scale).astype(np.float32)
            budgets.append({"episodes": n, "training": training.tolist(), "reserve": heldout.tolist(),
                            "center": center.tolist(), "scale": scale.tolist(),
                            "training_ids": [key for key, _ in selected]})
            control_rows.append({"name": name, "episodes": n, "results": controls(training, heldout)})
        groups.append({"name": name, "original": count, "unique": len(unique),
                       "train_episodes": len(train), "reserve_episodes": len(test),
                       "reserve_ids": [key for key, _ in test], "budgets": budgets})
    result = {"schema": "axon-robot-observations/v1", "source": "https://doi.org/10.24432/C5M89N",
              "license": "CC BY 4.0", "hashes": {str(i): digest for i, (_, digest) in EXPECTED.items()},
              "excluded": excluded, "groups": groups}
    for path, data in [(fixture, result), (baseline, {"schema": "axon-robot-baseline/v1", "rows": control_rows})]:
        with path.open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    print([(g["name"], g["original"], g["unique"], g["train_episodes"], g["reserve_episodes"]) for g in groups])
    print("excluded", excluded)


if __name__ == "__main__":
    main()
