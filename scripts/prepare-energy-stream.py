"""Chronological six-channel streams from UCI Appliances Energy Prediction.

Candanedo (2017), DOI 10.24432/C5VC8G, CC BY 4.0.
Normalize from the first 289 rows only; every subsequent observation is
predicted before assimilation. No future statistics or class labels.
Usage: python scripts/prepare-energy-stream.py <csv> <new-fixture>
"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

EXPECTED = "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d"
GROUPS = {
    "energy-indoor": ["Appliances", "lights", "T1", "RH_1", "T2", "RH_2"],
    "indoor": ["T3", "RH_3", "T4", "RH_4", "T5", "RH_5"],
    "weather": ["T6", "RH_6", "T_out", "RH_out", "Press_mm_hg", "Windspeed"],
}


def main():
    source, target = map(Path, sys.argv[1:])
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("source checksum mismatch")
    records = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    assert len(records) == 19735
    dates = [datetime.fromisoformat(row["date"]) for row in records]
    assert all(b-a == timedelta(minutes=10) for a,b in zip(dates,dates[1:]))
    groups = []
    for name, columns in GROUPS.items():
        values = np.asarray([[float(row[c]) for c in columns] for row in records])
        assert np.all(np.isfinite(values))
        center = values[:289].mean(axis=0)
        scale = np.maximum(np.max(np.abs(values[:289]-center),axis=0),1.0)
        normalized = ((values-center)/scale).astype(np.float32)
        groups.append({"name":name,"columns":columns,"center":center.tolist(),
                       "scale":scale.tolist(),"values":normalized.tolist()})
    fixture = {"schema":"axon-energy-stream/v1","source":"https://doi.org/10.24432/C5VC8G",
               "sha256":EXPECTED,"warmup_transitions":288,"groups":groups}
    with target.open("x",encoding="utf-8") as f:
        json.dump(fixture,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print("rows",len(records),"groups",len(groups),"evaluated per group",len(records)-289)


if __name__ == "__main__":
    main()
