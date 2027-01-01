"""Regression tests for reviewer-driven v0.2.0 development changes."""
from copy import deepcopy
from dataclasses import replace
import json

import pandas as pd
import pytest

from splitshiftlab import (ProtocolSpec, SplitResult, audit_split,
                           preflight_group_protocol, split_from_certificate)


def frame(groups):
    return pd.DataFrame([{'subject': f'P{i}', 'label': label, 'x': j}
                         for i, values in enumerate(groups) for j, label in enumerate(values)])


def spec(**kwargs):
    base = dict(target='label', group_col='subject', test_size=.5, min_class_support=2)
    base.update(kwargs)
    return ProtocolSpec(**base)


@pytest.mark.parametrize('budget, expected, logical, physical', [
    (1, 'undetermined', 1, 1), (2, 'feasible', 2, 2),
    (19, 'feasible', 2, 19), (20, 'feasible', 2, 20)])
def test_partial_search_reaches_witness(budget, expected, logical, physical):
    df = frame([[0]*5]*3 + [[1]*5]*3)
    report = preflight_group_protocol(df, spec(), max_class_allocations=budget)
    assert report['status'] == expected
    assert report['possible_group_allocations'] == 20
    assert report['search']['enumeration_candidates_examined'] == logical
    assert report['search']['physical_batch_candidates'] == physical
    assert report['search']['dp_witness_checks'] == 1
    if expected == 'feasible':
        assert split_from_certificate(df, spec(), report).audit['valid']
    else:
        assert report['certificate'] is None
        assert report['search']['termination_reason'] == 'enumeration_budget_exhausted'


@pytest.mark.parametrize('budget, expected', [(5, 'undetermined'), (6, 'infeasible')])
def test_no_witness_requires_complete_search(budget, expected):
    # Three pairwise separation constraints form an odd cycle.
    df = frame([[0,0,2,2,3,3], [0,0,1,1,3,3], [1,1,2,2,3,3], [3]*6])
    report = preflight_group_protocol(df, spec(), max_class_allocations=budget)
    assert report['status'] == expected
    assert report['search']['enumeration_complete'] == (budget == 6)
    assert report['certificate'] is None


@pytest.mark.parametrize('kind', ['missing_column', 'missing_group', 'missing_label', 'duplicate_column', 'ambiguous_group'])
def test_invalid_data_not_infeasible(kind):
    df = frame([[0, 0, 1, 1]]*4)
    if kind == 'missing_column': df = df.drop(columns='subject')
    elif kind == 'missing_group': df.loc[0, 'subject'] = None
    elif kind == 'missing_label': df.loc[0, 'label'] = None
    elif kind == 'duplicate_column': df = pd.concat([df, df[['label']]], axis=1)
    elif kind == 'ambiguous_group': df['subject'] = [1]*4 + ['1']*4 + ['P2']*4 + ['P3']*4
    report = preflight_group_protocol(df, spec())
    assert report['status'] == 'invalid_input'
    assert report['certificate'] is None
    assert report['evidence_type'] == 'not_a_feasibility_verdict'


def test_insufficient_total_rows_remains_mathematical_infeasibility():
    df = frame([[0, 1], [0, 1]])
    report = preflight_group_protocol(df, spec(min_train_rows=3, min_test_rows=3))
    assert report['status'] == 'infeasible'
    assert report['blockers'][0]['code'] == 'INSUFFICIENT_TOTAL_ROWS'


def test_group_cardinality_audit():
    df = frame([[0, 0, 1, 1]]*4)
    result = SplitResult(list(range(4, 16)), list(range(4)))
    report = audit_split(df, spec(), result)
    assert not report['valid']
    assert any('cardinality' in issue for issue in report['violations'])


def test_mixed_class_identity_roundtrip():
    df = frame([[1, '1', 1, '1']]*4)
    report = json.loads(json.dumps(preflight_group_protocol(df, spec())))
    assert report['status'] == 'feasible'
    assert len(report['class_identities']) == 2
    assert set(report['certificate']['per_class_train_counts']) == {'class:0', 'class:1'}
    assert set(report['certificate']['per_class_train_counts'].values()) == {4}
    assert split_from_certificate(df, spec(), report).audit['valid']


@pytest.mark.parametrize('mutation', ['count', 'group', 'fingerprint', 'protocol', 'status', 'schema', 'class_counts'])
def test_reconstruction_rejects_inconsistent_report(mutation):
    df = frame([[0, 0, 1, 1]]*4)
    report = deepcopy(preflight_group_protocol(df, spec()))
    if mutation == 'count': report['certificate']['training_rows'] += 1
    elif mutation == 'group': report['certificate']['validation_group_ids'] = ['P0']
    elif mutation == 'fingerprint': report['dataset_sha256'] = 'bad'
    elif mutation == 'protocol': report['specification']['test_size'] = .25
    elif mutation == 'status': report['status'] = 'undetermined'
    elif mutation == 'schema': report['schema_version'] = '1.0'
    elif mutation == 'class_counts': report['certificate']['per_class_train_counts']['0'] = 99
    with pytest.raises(ValueError):
        split_from_certificate(df, spec(), report)


def test_reconstruction_rejects_changed_data_or_spec():
    df = frame([[0, 0, 1, 1]]*4)
    report = preflight_group_protocol(df, spec())
    changed = df.copy(); changed.loc[0, 'x'] = 99
    with pytest.raises(ValueError, match='fingerprint'):
        split_from_certificate(changed, spec(), report)
    with pytest.raises(ValueError, match='specification'):
        split_from_certificate(df, replace(spec(), seed=9), report)


@pytest.mark.parametrize('limit', [0, -1, 1.5, True])
def test_invalid_budgets_raise(limit):
    with pytest.raises(ValueError):
        preflight_group_protocol(frame([[0, 1]]*4), spec(), max_class_allocations=limit)


def test_invalid_row_position_not_silently_truncated():
    df = frame([[0, 0, 1, 1]]*4)
    result = SplitResult(list(range(8,16)), [0.5]+list(range(1,8)))
    assert not audit_split(df, spec(), result)['valid']


def test_cli_materialize(tmp_path):
    from splitshiftlab.cli import main
    df = frame([[0, 0, 1, 1]]*4)
    csv = tmp_path/'data.csv'; df.to_csv(csv, index=False)
    report = tmp_path/'report.json'; out = tmp_path/'split.json'
    main(['preflight','--csv',str(csv),'--target','label','--group','subject',
          '--test-size','.5','--minimum-class-support','2','--output',str(report)])
    main(['materialize','--csv',str(csv),'--report',str(report),'--output',str(out)])
    payload = json.loads(out.read_text())
    assert payload['split']['audit']['valid']
    assert payload['split']['metadata']['method'] == 'certificate'


def test_cli_invalid_input_saves_report_and_exits_nonzero(tmp_path):
    from splitshiftlab.cli import main
    csv = tmp_path/'data.csv'; frame([[0, 1]]*4).drop(columns='subject').to_csv(csv,index=False)
    report = tmp_path/'report.json'
    with pytest.raises(SystemExit) as exc:
        main(['preflight','--csv',str(csv),'--target','label','--group','subject','--output',str(report)])
    assert exc.value.code == 2
    assert json.loads(report.read_text())['status'] == 'invalid_input'
