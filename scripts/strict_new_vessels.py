"""Keep only the windows of vessels that appear nowhere in the given raw AIS files.

Usage: strict_new_vessels.py IN.npz OUT.npz RAW.csv [RAW.csv ...]
"""
import json
import sys

import numpy as np


def raw_vessels(paths) -> set[int]:
    seen = set()
    for path in paths:
        with open(path) as f:
            col = next(f).rstrip("\n").split(",").index("MMSI")
            seen.update(line.split(",", col + 1)[col] for line in f)
    return {int(s) for s in seen if s.strip().isdigit()}


def keep_new(windows, mmsi, seen):
    new = ~np.isin(mmsi, np.fromiter(seen, dtype=np.int64, count=len(seen)))
    return windows[new], mmsi[new]


if __name__ == "__main__":
    src, out, *raw = sys.argv[1:]
    d = np.load(src)
    seen = raw_vessels(raw)
    w, m = keep_new(d["windows"], d["mmsi"], seen)
    np.savez_compressed(out, windows=w, mmsi=m)
    print(json.dumps({"windows_in": len(d["mmsi"]), "raw_vessels": len(seen), "windows_kept": len(m),
                      "vessels_kept": len(np.unique(m))}))
