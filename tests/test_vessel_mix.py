"""Tests for the count of vessel kinds."""
import json

import numpy as np
import pytest

from test_physbench import _genuine
from test_physbench_published import _script

V = _script("vessel_mix")


def test_kinds_of_ais_type_codes():
    want = {"37": "Sailing and pleasure", "36.0": "Sailing and pleasure", "52": "Towing and tug", "70": "Cargo", "89": "Tanker",
            "90": "Other", "0": "Not reported", "": "Not reported", "x": "Not reported", "30": "Fishing", "60": "Passenger"}
    assert {k: V.kind(k) for k in want} == want


def test_counts_use_the_first_reported_value_and_no_identifier(tmp_path, capsys):
    head = "MMSI,BaseDateTime,VesselType,TransceiverClass\n"
    (tmp_path / "a.csv").write_text(head + "999000001,t,,A\n999000002,t,70,\n999000001,t,37,B\ntorn\n,line,\n999000003,t,0,B\n")
    (tmp_path / "b.csv").write_text(head + "999000002,t,80,A\n")
    assert V.reported([tmp_path / "a.csv", tmp_path / "b.csv"])[999000001] == ["37", "A"]
    g = _genuine(6)
    np.savez(tmp_path / "d.npz", windows=g[:5], mmsi=np.array([999000001] * 3 + [999000002] * 2))
    np.savez(tmp_path / "t.npz", windows=g[5:], mmsi=np.array([999000004]))
    args = ["--raw", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--development", str(tmp_path / "d.npz"),
            "--test", str(tmp_path / "t.npz"), "--out", str(tmp_path / "out")]
    r = V.main(args)["result"]
    assert r["development"]["kind"] == {"vessels": {"Sailing and pleasure": 1, "Cargo": 1},
                                        "windows": {"Sailing and pleasure": 3, "Cargo": 2}}
    assert r["development"]["transceiver_class"]["windows"] == {"A": 5} and r["test"]["kind"]["vessels"] == {"Not reported": 1}
    text = (tmp_path / "out" / "mix.json").read_text()
    assert "99900" not in text + capsys.readouterr().out and json.loads(text)["result"] == r
    with pytest.raises(FileExistsError):
        V.main(args)
