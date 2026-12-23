"""Count the kinds of vessels in the curated files, by vessel and by window.

    python scripts/vessel_mix.py --raw DAY1.csv DAY2.csv --development A.npz B.npz --test STRICT.npz --out runs/mac/NEW_FOLDER

The kind comes from the raw files, as the first type and transceiver class that a vessel reports. The output
holds counts only and no vessel identifier.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from mac_study import git_state, sha256_file  # noqa: E402
from coves.physbench.study import load_pool  # noqa: E402

KINDS = (("Fishing", {30}), ("Towing and tug", {31, 32, 52}), ("Sailing and pleasure", {36, 37}),
         ("Passenger", set(range(60, 70))), ("Cargo", set(range(70, 80))), ("Tanker", set(range(80, 90))))


def kind(code: str) -> str:
    """The group of an AIS type code. An empty or zero code says nothing."""
    try:
        number = int(float(code))
    except ValueError:
        return "Not reported"
    return "Not reported" if number == 0 else next((name for name, codes in KINDS if number in codes), "Other")


def reported(paths) -> dict[int, list[str]]:
    """Vessel -> [type code, transceiver class], each the first value that is not empty."""
    out: dict[str, list[str]] = {}
    done: set[str] = set()
    for path in paths:
        with open(path) as f:
            head = next(f).lstrip("\ufeff").rstrip("\n").split(",")
            where = head.index("VesselType"), head.index("TransceiverClass")
            if head[0] != "MMSI":
                raise ValueError(f"{path} does not start with the column MMSI")
            for line in f:
                vessel = line.split(",", 1)[0]
                if vessel in done:
                    continue
                cells = line.rstrip("\n").split(",")
                if len(cells) != len(head):
                    continue
                now = out.setdefault(vessel, ["", ""])
                for i, w in enumerate(where):
                    now[i] = now[i] or cells[w].strip()
                if all(now):
                    done.add(vessel)
    return {int(k): v for k, v in out.items() if k.isdigit()}


def shares(vessels: np.ndarray, info: dict[int, list[str]]) -> dict:
    """Counts by vessel and by window for the vessel identifiers of one set of windows."""
    ids, windows = np.unique(vessels, return_counts=True)
    out = {"vessels": len(ids), "windows": int(windows.sum())}
    for field, i, name in (("kind", 0, kind), ("transceiver_class", 1, lambda c: c or "Not reported")):
        by_vessel, by_window = Counter(), Counter()
        for v, n in zip(ids.tolist(), windows.tolist()):
            label = name(info.get(v, ["", ""])[i])
            by_vessel[label] += 1
            by_window[label] += n
        out[field] = {"vessels": dict(by_vessel.most_common()), "windows": dict(by_window.most_common())}
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", nargs="+", required=True)
    p.add_argument("--development", nargs="+", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    info = reported(a.raw)
    record = {"args": {**vars(a), "out": str(a.out)}, "git": git_state(),
              "input_sha256": {f: sha256_file(f) for f in [*a.raw, *a.development, a.test]},
              "result": {"development": shares(load_pool(a.development)[1], info), "test": shares(load_pool([a.test])[1], info)}}
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "mix.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record["result"], indent=1))
    return record


if __name__ == "__main__":
    main()
