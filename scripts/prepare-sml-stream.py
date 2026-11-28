"""Independent chronological SML2010 sensor stream (UCI, CC BY 4.0).
https://doi.org/10.24432/C5RS3S. Only valid adjacent 15-minute pairs.
Usage: python scripts/prepare-sml-stream.py <raw-dir> <new-fixture>
"""
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HASHES = [
    "bd5a4c4f1f6a0652258179c9963fb5c90885eedee4a981617898c18d6b5c4541",
    "1c008643381903a51557a0599cbd7706ae71b07f2d449d165b17f13b6e12a97e",
]
GROUPS = {
    "indoor-sml": [2, 3, 5, 6, 7, 8],
    "outdoor-sml": [9, 10, 13, 17, 21, 22],
}


def main():
    source, target = map(Path, sys.argv[1:])
    records = []
    for i, digest in enumerate(HASHES, 1):
        raw = (source / f"NEW-DATA-{i}.T15.txt").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        records.extend(line.split() for line in raw.decode("ascii").splitlines()
                       if line.strip() and not line.startswith("#"))
    assert all(len(row) == 24 for row in records)
    records.sort(key=lambda r: datetime.strptime(" ".join(r[:2]), "%d/%m/%Y %H:%M"))
    groups = []
    for name, columns in GROUPS.items():
        rows = []
        for r in records:
            try:
                values = [float(r[c]) for c in columns]
            except ValueError:
                continue
            if np.all(np.isfinite(values)):
                rows.append((datetime.strptime(" ".join(r[:2]), "%d/%m/%Y %H:%M"), values))
        assert len({t for t, _ in rows}) == len(rows)
        gaps = [i for i, (a, b) in enumerate(zip(rows, rows[1:])) if b[0] - a[0] != timedelta(minutes=15)]
        data = np.asarray([v for _, v in rows])
        center = data[:289].mean(axis=0)
        scale = np.maximum(np.abs(data[:289] - center).max(axis=0), 1.0)
        groups.append({"name": name, "columns": columns, "gaps": gaps,
                       "values": ((data - center) / scale).astype(np.float32).tolist(),
                       "center": center.tolist(), "scale": scale.tolist()})
    with target.open("x", encoding="utf-8") as f:
        json.dump({"schema":"axon-energy-stream/v1", "source":"https://doi.org/10.24432/C5RS3S",
                   "warmup_transitions":288, "hashes":HASHES, "groups":groups}, f, separators=(",",":"),allow_nan=False)
        f.write("\n")
    print("records", len(records), [(g["name"], len(g["values"]), len(g["gaps"])) for g in groups])


if __name__ == "__main__":
    main()
