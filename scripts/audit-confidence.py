"""Summarize the prospective confidence audit and validation-only selection.

Select lowest work among candidates within 10% of best validation MSE.
No test scores enter selection. This is an offline controller diagnostic,
not autonomous model choice in the production runtime.
"""
import json
import statistics
import sys
from pathlib import Path


def group(rows, split):
    scores = [s for r in rows for s in r[split]]
    return {"mse": statistics.mean(s["mse"] for s in scores),
            "exact": sum(s["exact"] for s in scores),
            "practical": sum(s["practical"] for s in scores),
            "cases": sum(s["cases"] for s in scores)}


def confidence(rows, split):
    scores = [s for r in rows for s in r["confidence"][split]]
    return {key: sum(s[key] for s in scores)
            for key in ("cases", "accepted", "covered", "accepted_bad", "outside", "work")}


def summarize(rows):
    return {"iid": group(rows, "iid"), "ood": group(rows, "ood"),
            "validation": group(rows, "validation"),
            "confidence": {s: confidence(rows, s) for s in ("iid", "ood", "drift")},
            "mean_work": statistics.mean(r["update_work"] + r["selection_work"] for r in rows),
            "mean_fit_work": statistics.mean(r["confidence"]["fit_work"] for r in rows),
            "max_fit_live": max(r["confidence"]["fit_live"] for r in rows),
            "median_radius": statistics.median(r["confidence"]["radius"] for r in rows)}


def main():
    log, output = map(Path, sys.argv[1:])
    marker = "AXON_STRESS_AUDIT "
    results = [json.loads(line[len(marker):])
               for line in log.read_text(encoding="utf-8").splitlines()
               if line.startswith(marker)]
    if len(results) != 1 or len(results[0]) != 160:
        raise ValueError("expected 160 prospective campaigns")
    rows = results[0]
    assert len({(r["family"],r["world"],r["rule"]) for r in rows}) == 160
    rules = sorted({r["rule"] for r in rows})
    families = sorted({r["family"] for r in rows})
    assert len(rules) == 5 and len(families) == 8
    selected = []
    for family in families:
        for world in range(8,12):
            candidates = [r for r in rows if r["family"] == family and r["world"] == world]
            assert len(candidates) == 5
            loss = lambda r: group([r], "validation")["mse"]
            work = lambda r: r["update_work"] + r["selection_work"]
            best = min(map(loss,candidates))
            winner = min((r for r in candidates if loss(r) <= best*1.1),
                         key=lambda r: (work(r),loss(r),r["rule"]))
            selected.append(winner)
    summary = {rule:summarize([r for r in rows if r["rule"] == rule]) for rule in rules}
    noise = {str(world):{rule:summarize([r for r in rows if r["rule"] == rule and r["world"] == world])
                        for rule in rules} for world in range(8,12)}
    report = {"schema":"axon-confidence-audit/v1","campaigns":len(rows),
              "updates":sum(r["updates"] for r in rows),"fixed":summary,
              "selected":summarize(selected),"selection_sweep_work":sum(r["update_work"]+r["selection_work"] for r in rows),
              "selected_rules":[{"family":r["family"],"world":r["world"],"rule":r["rule"]} for r in selected],
              "by_world":noise}
    with output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    for rule,r in [*summary.items(),("selected",report["selected"])]:
        print(rule, "iid",r["iid"]["mse"],"ood",r["ood"]["mse"],"radius",r["median_radius"],
              "iid conf",r["confidence"]["iid"],"ood conf",r["confidence"]["ood"],"drift conf",r["confidence"]["drift"],
              "work",round(r["mean_work"]),"fit",round(r["mean_fit_work"]))
    for world,rs in noise.items():
        print("world",world,[(k,r["iid"]["mse"],r["ood"]["mse"]) for k,r in rs.items()])


if __name__ == "__main__":
    main()
