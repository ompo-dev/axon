"""Independent batch controls and frozen pilot selection for the stress log.

Usage: python scripts/audit-synaptic-stress.py <log> <new-report.json>
NumPy is an offline diagnostic dependency, not an AXON runtime dependency.
"""
import json
import os
import runpy
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

matrix = runpy.run_path(str(Path(__file__).with_name("audit-cubic-baseline.py")))["matrix"]


def flatten(phases):
    return [pair for phase in phases for pair in phase]


def xy(samples):
    return np.asarray([s[0] for s in samples], dtype=np.float64), np.asarray([s[1] for s in samples], dtype=np.float64)


def evaluate(prediction, expected):
    e = np.mean((prediction - expected) ** 2, axis=1)
    return {
        "mse": float(np.mean(e)),
        "max_mse": float(np.max(e)),
        "exact": int(np.count_nonzero(e <= 1e-4)),
        "practical": int(np.count_nonzero(e <= 1e-2)),
        "cases": len(e),
    }


def rbf(a, b):
    distances = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    return np.exp(-distances / (2 * 0.8**2))


def controls(data):
    train = flatten(data["train"])
    tx, ty = xy(train)
    tests = {name: flatten(data[name]) for name in ("validation", "iid", "ood")}
    for degree in (0, 1, 2, 3, 4, "rbf"):
        start = time.perf_counter_ns()
        if degree == "rbf":
            kernel = rbf(tx, tx)
            kernel.flat[::len(kernel)+1] += 0.01
            w = np.linalg.solve(kernel, ty)
            payload = kernel.nbytes + ty.nbytes + tx.nbytes
            rank = None
            predict = lambda samples: rbf(xy(samples)[0], tx) @ w
        else:
            x, y = matrix(train, degree)
            w, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
            payload = x.nbytes + y.nbytes
            rank = int(rank)
            predict = lambda samples: matrix(samples, degree)[0] @ w
        elapsed = time.perf_counter_ns() - start
        row = {"family": data["family"], "world": data["world"], "rule": str(degree),
               "fit_ns": elapsed, "matrix_payload_bytes": payload, "weights_bytes": w.nbytes, "rank": rank}
        for name, samples in tests.items():
            row[name] = evaluate(predict(samples), xy(samples)[1])
        yield row


def avg(scores):
    return statistics.mean(s["mse"] for s in scores)


def totals(rows, split):
    cells = [s for r in rows for s in r[split]]
    return {
        "mse": avg(cells),
        "exact": sum(s["exact"] for s in cells),
        "practical": sum(s["practical"] for s in cells),
        "cases": sum(s["cases"] for s in cells),
        "worst_mse": max(s["max_mse"] for s in cells),
    }


def main():
    log, output = map(Path, sys.argv[1:])
    data = []
    rows = None
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith("AXON_STRESS_DATA "):
            data.append(json.loads(line.split(" ", 1)[1]))
        elif line.startswith("AXON_STRESS_AUDIT "):
            if rows is not None:
                raise ValueError("duplicate result marker")
            rows = json.loads(line.split(" ", 1)[1])
    if len(data) != 40 or rows is None or len(rows) != 720:
        raise ValueError("incomplete stress audit")
    families = sorted({d["family"] for d in data})
    choices = sorted({(r["rule"], r["policy"]) for r in rows})
    assert len(choices) == 18 and len(families) == 8
    assert len({(r["family"],r["world"],r["rule"],r["policy"]) for r in rows}) == 720
    selected = []
    for family in families:
        # Pilot worlds 0/1 only; no evaluation-world scores or test splits
        # enter this selection. The candidate sweep itself is charged.
        candidates = []
        for rule, policy in choices:
            pilot = [r for r in rows if r["family"] == family and r["world"] < 2 and r["rule"] == rule and r["policy"] == policy]
            assert len(pilot) == 2
            work = sum(r["update_work"]+r["selection_work"] for r in pilot)
            candidates.append((totals(pilot,"validation")["mse"],work,rule,policy))
        loss, work, rule, policy = min(candidates)
        chosen = [r for r in rows if r["family"] == family and r["world"] >= 2 and r["rule"] == rule and r["policy"] == policy]
        assert len(chosen) == 3
        selected.append({"family":family,"rule":rule,"policy":policy,"pilot_mse":loss,
                         "pilot_sweep_work":sum(c[1] for c in candidates),
                         "pilot_winner_work":work,
                         "iid":totals(chosen,"iid"),"ood":totals(chosen,"ood"),
                         "evaluation_work":sum(r["update_work"]+r["selection_work"] for r in chosen)})
    summary = []
    for rule, policy in choices:
        group = [r for r in rows if r["world"] >= 2 and r["rule"] == rule and r["policy"] == policy]
        assert len(group) == 24
        summary.append({"rule":rule,"policy":policy,"iid":totals(group,"iid"),"ood":totals(group,"ood"),
                        "mean_work":statistics.mean(r["update_work"]+r["selection_work"] for r in group),
                        "median_training_ns":statistics.median(r["training_ns"] for r in group),
                        "peak_live":max(r["peak_live"] for r in group),
                        "max_replay_payload":max(r["memory_capacity_payload"] for r in group)})
    baseline = [r for d in data for r in controls(d)]
    result = {"schema":"axon-synaptic-stress/v1","numpy":np.__version__,"campaigns":len(rows),
              "updates":sum(r["updates"] for r in rows),"pilot_worlds":[0,1],"evaluation_worlds":[2,3,4],
              "fixed":summary,"selected":selected,"batch":baseline,"rows":rows}
    with output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("campaigns",len(rows),"updates",result["updates"],"batch",len(baseline))
    for r in sorted(summary,key=lambda x:x["iid"]["mse"]):
        print(r["rule"],r["policy"],"iid",r["iid"]["mse"],r["iid"]["exact"],r["iid"]["practical"],"ood",r["ood"]["mse"],r["ood"]["exact"],r["ood"]["practical"],"work",round(r["mean_work"]))
    for r in selected:
        print("selected",r["family"],r["rule"],r["policy"],r["iid"]["mse"],r["ood"]["mse"])


if __name__ == "__main__":
    main()
