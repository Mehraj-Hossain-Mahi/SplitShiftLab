"""SplitShiftLab 0.2.0 checks. Use with pytest or run directly with Python.

Group cardinality follows ceil(G * decimal representation of normalized p).
The module uses only public APIs. It writes no persistent data.
"""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd
from splitshiftlab import (ProtocolSpec, SplitResult, audit_split, generate_split,
                           preflight_group_protocol, split_from_certificate)


def sample():
    df = pd.DataFrame({"subject": [f"ID{i:02d}" for i in range(25)],
                       "label": [i % 2 for i in range(25)], "x": range(25)})
    spec = ProtocolSpec(target="label", group_col="subject", mode="group",
                        test_size=0.28, min_train_rows=18, min_test_rows=7)
    return df, spec


def test_decimal_preflight():
    df, spec = sample()
    report = preflight_group_protocol(df, spec)
    assert report["required_validation_groups"] == 7, report["required_validation_groups"]
    assert report["status"] == "feasible", report["status"]
    split = split_from_certificate(df, spec, json.loads(json.dumps(report)))
    assert split.audit["valid"] and len(split.test_idx) == 7
    assert len(split.train_idx) == 18


def test_group_generator():
    df, spec = sample()
    split = generate_split(df, replace(spec, min_train_rows=1, min_test_rows=1),
                           max_attempts=2)
    assert len(split.test_idx) == 7, len(split.test_idx)
    assert split.audit["valid"]


def test_group_audit():
    df, spec = sample()
    loose = replace(spec, min_train_rows=1, min_test_rows=1)
    def audit(k):
        return audit_split(df, loose, SplitResult(list(range(k, 25)), list(range(k))))
    assert audit(7)["valid"], audit(7)["violations"]
    assert not audit(8)["valid"], "Wrong count accepted"


def test_adjacent_fractions():
    df, spec = sample()
    for p, expected in [(0.27999999999999997, 7), (0.2800000000000001, 8),
                        (0.25, 7), (0.32, 8), (0.04, 1)]:
        r = preflight_group_protocol(df, replace(spec, test_size=p, min_train_rows=1,
                                                min_test_rows=1))
        assert r["required_validation_groups"] == expected, (p, r)
        assert r["status"] == "feasible", (p, r)


def test_search_limits_and_witness():
    df = pd.DataFrame([(f"P{i}", i // 3) for i in range(6) for _ in range(5)],
                      columns=["subject", "label"])
    spec = ProtocolSpec(target="label", group_col="subject", test_size=.5,
                        min_class_support=2)
    for budget, expected in [(1, "undetermined"), (2, "feasible")]:
        r = preflight_group_protocol(df, spec, max_class_allocations=budget)
        assert r["status"] == expected, r["status"]
        assert r["search"]["physical_batch_candidates"] <= budget
        if budget == 1:
            assert r["certificate"] is None
            assert r["search"]["termination_reason"] == "enumeration_budget_exhausted"
        else:
            s = split_from_certificate(df, spec, json.loads(json.dumps(r)))
            assert s.audit["valid"] and not set(s.train_idx).intersection(s.test_idx)
    assert preflight_group_protocol(df, replace(spec, min_class_support=8))["status"] == "infeasible"
    assert preflight_group_protocol(df.drop(columns=["subject"]), spec)["status"] == "invalid_input"
    assert preflight_group_protocol(df, spec, max_rows=29)["status"] == "undetermined"


def test_complete_exclusion():
    # Labels 0, 1 and 2 require the three incident pairs to be separated.
    groups = [[0,0,2,2,3,3], [0,0,1,1,3,3], [1,1,2,2,3,3], [3]*6]
    df = pd.DataFrame([(f"P{i}", y) for i, group in enumerate(groups) for y in group],
                      columns=["subject", "label"])
    spec = ProtocolSpec(target="label", group_col="subject", test_size=.5,
                        min_class_support=2)
    for budget, expected in [(5, "undetermined"), (6, "infeasible")]:
        r = preflight_group_protocol(df, spec, max_class_allocations=budget)
        assert r["status"] == expected, r["status"]
        assert r["certificate"] is None


def test_cli_roundtrip():
    df, _ = sample()
    with TemporaryDirectory() as work:
        base = Path(work)
        data, report, split = [base / n for n in ("input.csv", "report.json", "split.json")]
        df.to_csv(data, index=False)
        def run(*args):
            proc = subprocess.run([sys.executable, "-m", "splitshiftlab", *map(str, args)],
                                  text=True, capture_output=True)
            assert proc.returncode == 0, proc.stdout + proc.stderr
        run("preflight", "--csv", data, "--target", "label", "--group", "subject",
            "--test-size", "0.28", "--min-train-rows", "18",
            "--min-validation-rows", "7", "--output", report)
        status = json.loads(report.read_text(encoding="utf-8"))["status"]
        assert status == "feasible", status
        run("materialize", "--csv", data, "--report", report, "--output", split)
        payload = json.loads(split.read_text(encoding="utf-8"))["split"]
        assert payload["audit"]["valid"] and len(payload["test_idx"]) == 7


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    tests = [v for k, v in globals().copy().items() if k.startswith("test_") and callable(v)]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as exc:
            failures += 1
            print(f"FAIL {test.__name__} | {type(exc).__name__} | {exc}")
        else:
            print(f"PASS {test.__name__}")
    print(f"{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(int(failures > 0))
