"""Check wave_m3.py output from the instrumented Q8-self build, in a fresh directory."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def load(directory, arm, sampled):
    run = json.loads((directory / f"{arm}-{sampled}.json").read_text())
    assert run["arm"] == arm and run["sampled"] == sampled
    mode = "sample" if sampled else "greedy"
    rows = {}
    for row in run["rows"]:
        case = row["case"]
        assert case not in rows and len(row["tokens"]) == row["predicted_n"] > 0
        if case.isdecimal() or case == "4k":
            data = (directory / f"{arm}-{mode}-{case}.bin").read_bytes()
            assert len(data) == 248320 * 4
            assert all(math.isfinite(x) for x, in struct.iter_unpack("<f", data))
            row["logits_sha256"] = hashlib.sha256(data).hexdigest()
        rows[case] = row
    return rows


def check(directory):
    long_cases = {"16456", "12200", "15000"}
    standard = {"4k", "prose", "code", "edit", "warm"}
    expected_cases = {
        "segment": {"16456", "20480"},
        "ladder": long_cases,
        "both": long_cases | standard,
        "default": long_cases,
    }
    comparisons = 0
    logits = 0
    failures = []
    for sampled in (False, True):
        reference = load(directory, "off", sampled)
        for arm in ("segment", "ladder", "both", "default"):
            rows = load(directory, arm, sampled)
            assert rows.keys() == expected_cases[arm]
            for case, row in rows.items():
                ref = reference[case]
                assert row["input_sha256"] == ref["input_sha256"]
                if case in ("12200", "15000"):
                    expected = 11776 if case == "12200" else 14848
                    if arm == "default" and case == "12200":
                        expected = 0
                    assert row["cache_n"] == expected and ref["cache_n"] == 0
                for key in ("tokens", "logits_sha256"):
                    if row.get(key) != ref.get(key):
                        failures.append((sampled, arm, case, key))
                comparisons += 1
                logits += int("logits_sha256" in row)
    assert (comparisons, logits) == (32, 24)
    if failures:
        raise SystemExit(f"Mismatch: {failures}")
    print("32 generated ID arrays and 24 finite full-vocabulary prompt logit arrays matched")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
