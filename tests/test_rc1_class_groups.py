"""Group-incidence blocker, guards and a joint constraint counterexample."""
import json
import pandas as pd
import pytest
from splitshiftlab import ProtocolSpec, preflight_group_protocol


def run(groups, m=2, budget=1, **caps):
    frame = pd.DataFrame([(f"P{i}", label) for i, g in enumerate(groups) for label in g],
                         columns=["subject", "label"])
    spec = ProtocolSpec(target="label", group_col="subject", test_size=.5, min_class_support=m)
    return json.loads(json.dumps(preflight_group_protocol(
        frame, spec, max_class_allocations=budget, **caps)))


@pytest.mark.parametrize("budget", [1, 5, 6, 250000])
def test_confined_class_has_no_two_sided_support(budget):
    report = run([[0]*10, [1]*10, [1]*10, [1]*10], budget=budget)
    assert report["status"] == "infeasible"
    assert report["class_group_counts"] == {"0": 1, "1": 3}
    assert report["classes_with_insufficient_groups"] == ["0"]
    assert report["certificate"] is None
    assert report["evidence_type"] == "necessary_condition"
    search = report["search"]
    assert search["termination_reason"] == report["blockers"][0]["code"] == "INSUFFICIENT_CLASS_GROUPS"
    assert search["enumeration_candidates_examined"] == search["physical_batch_candidates"] == 0
    assert search["dp_witness_checks"] == 0
    assert not search["enumeration_complete"]


def test_one_group_per_class_allowed_if_m_zero():
    assert run([[0]*4, [1]*4], m=0)["status"] == "feasible"


def test_two_groups_at_boundary_are_valid():
    report = run([[0,0,1,1], [0,0,1,1]])
    assert report["status"] == "feasible"
    assert report["certificate"]["witness_verified"]


def test_caps_checked_before_incidence():
    assert run([[0]*4, [1]*4], max_rows=7)["search"]["termination_reason"] == "input_resource_cap"


def test_global_deficiency_precedence():
    assert run([[0], [1]*5])["blockers"][0]["code"] == "INSUFFICIENT_GLOBAL_CLASS_SUPPORT"


def test_distinct_class_keys_and_multiple_violations():
    report = run([[1]*4, ["1"]*4])
    assert report["class_group_counts"] == {"class:0": 1, "class:1": 1}
    assert report["classes_with_insufficient_groups"] == ["class:0", "class:1"]


def test_missing_label_remains_invalid():
    assert run([[0]*4, [None]*4])["status"] == "invalid_input"


@pytest.mark.parametrize("budget,reason", [(5,"enumeration_budget_exhausted"), (6,"NO_VALID_CLASS_SUPPORT_ALLOCATION")])
def test_pairwise_separation_triangle(budget, reason):
    report = run([[0,0,2,2,3,3], [0,0,1,1,3,3], [1,1,2,2,3,3], [3]*6], budget=budget)
    assert min(report["class_group_counts"].values()) == 2
    assert report["search"]["termination_reason"] == reason
    assert report["search"]["enumeration_candidates_examined"] == budget
    if budget == 6:
        assert report["class_support_search_exhausted"] is True
        assert report["evidence_type"] == "complete_enumeration"
