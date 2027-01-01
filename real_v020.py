"""Reproduce the two class-support boundaries using only verified CSVs."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def check_inputs(har, mh):
    source = ROOT/'reproducibility/dataset_provenance.json'
    expected = json.loads(source.read_text(encoding='utf-8-sig'))
    result = {}
    for name, path, key in [('uci_har', har, 'development_csv_sha256'),
                            ('mhealth', mh, 'prepared_csv_sha256')]:
        if not path.is_file() or 'official_test' in path.name.lower():
            raise SystemExit(f'Expected a development CSV for {name}. Check --har and --mh.')
        result[name] = digest(path)
        if result[name] != expected[name][key]:
            raise SystemExit(f'File digest mismatch for {name}. Use the original development export.')
    return result


def require(flag, message):
    if not flag:
        raise RuntimeError(message)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ('har','mh','out'):
        ap.add_argument('--'+flag, type=Path, required=True)
    args = ap.parse_args()
    fingerprints = check_inputs(args.har, args.mh)
    import numpy as np
    import pandas as pd
    import splitshiftlab as ssl
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/'inputs.json',dict(version=ssl.__version__, sha256=fingerprints))
    rows = []
    for name, path, p, k, m in [('har',args.har,.25,6,322), ('mh',args.mh,.30,3,3174)]:
        df = pd.read_csv(path)
        caps = {} if name=='har' else {'max_rows':1300000}
        limited = {'max_class_allocations':1} if name=='har' else {}
        cases = [(m,limited,'undetermined', 'enumeration_budget_exhausted' if name=='har' else 'input_resource_cap'),
                 (m,caps,'feasible','verified_witness'),
                 (m+1,caps,'infeasible','NO_VALID_CLASS_SUPPORT_ALLOCATION')]
        for threshold,limits,status,reason in cases:
            protocol = ssl.ProtocolSpec(target='label',group_col='subject',test_size=p,
                                        min_class_support=threshold)
            report = ssl.preflight_group_protocol(df, protocol, **limits)
            tag = name+('_limited' if status=='undetermined' else str(threshold))
            dest = args.out/(tag+'.json')
            save(dest, report)
            search = report['search']
            require(report['status']==status and search['termination_reason']==reason,tag)
            require(report['required_validation_groups']==k,tag)
            if status=='feasible':
                split = ssl.split_from_certificate(df, protocol, json.loads(dest.read_text(encoding='utf-8')))
                train, valid = map(np.asarray, (split.train_idx, split.test_idx))
                require(split.audit['valid'] and not split.excluded_idx,tag)
                require(np.array_equal(np.sort(np.r_[train,valid]),np.arange(len(df))), tag)
                a,b = df.subject.iloc[train],df.subject.iloc[valid]
                require(b.nunique()==k and set(a).isdisjoint(b),tag)
                for idx in (train,valid):
                    n = df.label.iloc[idx].value_counts().reindex(df.label.unique(),fill_value=0)
                    require(n.min()>=threshold,tag)
                save(args.out/(name+'_split.json'), dict(version=ssl.__version__,split=split.to_dict()))
                del split, train, valid, a, b, idx
            else:
                require(report['certificate'] is None,tag)
                if status=='infeasible':
                    require(search['enumeration_complete'] and search['enumeration_candidates_examined']
                            ==report['possible_group_allocations'],tag)
            print(tag,status,reason,flush=True)
            rows.append(dict(case=tag,status=status,reason=reason,minimum=threshold,
                             examined=search['enumeration_candidates_examined']))
        del df
    save(args.out/'summary.json',rows)


if __name__ == '__main__':
    main()
