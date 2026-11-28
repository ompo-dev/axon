"""Independent float64 batch least-squares reference for the Rust audit.

Requires NumPy; does not participate in AXON training or runtime. Run:
python scripts/audit-cubic-baseline.py <audit.log> <new-report.json>
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np


def matrix(samples, degree):
    x = np.asarray([row[0] for row in samples], dtype=np.float64)
    y = np.asarray([row[1] for row in samples], dtype=np.float64)
    terms = [np.ones(len(x))]
    for order in range(1, degree + 1):
        for indices in itertools.combinations_with_replacement(range(x.shape[1]), order):
            terms.append(np.prod(x[:, indices], axis=1))
    return np.column_stack(terms), y


def score(weights, samples, degree):
    x, y = matrix(samples, degree)
    errors = np.mean((x @ weights - y) ** 2, axis=1)
    return {
        "correct": int(np.count_nonzero(errors <= 1e-4)),
        "mse": float(np.mean(errors)),
        "errors": errors.tolist(),
    }


def main():
    log, output = map(Path, sys.argv[1:])
    marker = "AXON_CUBIC_DATASETS "
    datasets = [
        json.loads(line[len(marker):])
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.startswith(marker)
    ]
    if len(datasets) != 1 or len(datasets[0]) != 10:
        raise ValueError("expected exactly ten logged datasets")
    rows = []
    for data in datasets[0]:
        a, b = data["train"]
        for degree in (2, 3, 4):
            start = time.perf_counter_ns()
            x, y = matrix(a + b, degree)
            weights, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
            elapsed = time.perf_counter_ns() - start
            rows.append({
                "world": data["world"],
                "quartic": data["quartic"],
                "degree": degree,
                "unique_train_rows": len(x),
                "rank": int(rank),
                "features": x.shape[1],
                "matrix_payload_bytes": x.nbytes + y.nbytes,
                "weights_bytes": weights.nbytes,
                "fit_ns": elapsed,
                "after_a": score(weights, data["test"][0], degree),
                "after_b": score(weights, data["test"][1], degree),
            })
    with output.open("x", encoding="utf-8") as f:
        json.dump({"schema": "axon-cubic-batch-reference/v1", "numpy": np.__version__, "rows": rows}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
