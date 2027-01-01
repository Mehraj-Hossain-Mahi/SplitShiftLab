"""Fixed-seed independent exhaustive oracle and bounded-search validation.

Run from repository root: python examples/validate_v020_correctness.py
Does not download or access protected test data. Oracle uses Python lists and
combinations rather than the package's group aggregation, DP or search code.
"""
import argparse
from collections import Counter
from itertools import combinations
from decimal import Decimal
from math import ceil, comb
import json
import platform
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from splitshiftlab import __version__, ProtocolSpec, preflight_group_protocol, split_from_certificate


def oracle(groups, fraction, r_t, r_v, m):
    all_classes = set(x for group in groups for x in group)
    k = ceil(len(groups) * Decimal(str(fraction)))
    if not 1 <= k < len(groups):
        return False
    for subset in combinations(range(len(groups)), k):
        va = [x for i in subset for x in groups[i]]
        tr = [x for i, g in enumerate(groups) if i not in subset for x in g]
        if len(tr) < r_t or len(va) < r_v:
            continue
        if all(tr.count(c) >= m and va.count(c) >= m for c in all_classes):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=20261207)
    parser.add_argument('--instances', type=int, default=1000)
    parser.add_argument('--output', type=Path, default=Path('out/v020_demo/correctness.json'))
    args = parser.parse_args()
    rng = random.Random(args.seed)
    counts = Counter(); errors = []; cases = []
    for i in range(args.instances):
        g, c = rng.randint(2, 9), rng.randint(1, 4)
        groups = [[rng.randrange(c) for _ in range(rng.randint(1, 12))] for _ in range(g)]
        p = rng.choice([.2, .25, .34, .5, .7, .8])
        n = sum(map(len, groups))
        rt, rv, m = rng.randint(1, n), rng.randint(1, n), rng.randint(0, 5)
        expected = oracle(groups,p,rt,rv,m)
        df = pd.DataFrame([(f'P{j}',x) for j, row in enumerate(groups) for x in row],columns=['subject','label'])
        spec = ProtocolSpec(target='label', group_col='subject', test_size=p, min_train_rows=rt, min_test_rows=rv, min_class_support=m)
        counts['oracle_feasible' if expected else 'oracle_infeasible'] += 1
        record = {'case':i,'groups':groups,'fraction':p,'min_train_rows':rt,'min_validation_rows':rv,'min_class_support':m,'oracle_feasible':expected,'runs':[]}
        for mode, budget in [('full', max(1,comb(g,ceil(g * Decimal(str(p)))))), ('bounded', rng.randint(1,5))]:
            report = preflight_group_protocol(df,spec,max_class_allocations=budget)
            status = report['status']; counts[f'{mode}_{status}'] += 1
            wrong = (status == 'feasible' and not expected) or (status == 'infeasible' and expected) or (mode == 'full' and status not in ('feasible','infeasible')) or (status not in ('feasible','infeasible','undetermined'))
            if wrong: errors.append({'case':i,'mode':mode,'type':'verdict','actual':status})
            if status == 'feasible':
                cert = report['certificate']; selected = {int(x[1:]) for x in cert['validation_group_ids']}
                va = [x for j in selected for x in groups[j]]
                tr = [x for j, row in enumerate(groups) if j not in selected for x in row]
                valid = (len(selected) == ceil(g * Decimal(str(p))) and len(tr) >= rt and len(va) >= rv and all(tr.count(x)>=m and va.count(x)>=m for x in set(tr+va)))
                if not valid: errors.append({'case':i,'mode':mode,'type':'invalid_witness'})
                try: split_from_certificate(df,spec,report)
                except ValueError: errors.append({'case':i,'mode':mode,'type':'reconstruction'})
            if report['search']['physical_batch_candidates'] > budget:
                errors.append({'case':i,'mode':mode,'type':'budget_overrun'})
            record['runs'].append({'mode':mode,'budget':budget,'status':status,'search':report['search'],'evidence_type':report['evidence_type']})
        cases.append(record)
    payload = {'software_version':__version__,'seed':args.seed,'instances':args.instances,'solver_calls':2*args.instances,'environment':{'python':sys.version.split()[0],'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__},'counts':dict(counts),'errors':errors,'cases':cases}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({k:v for k,v in payload.items() if k!='cases'},indent=2))
    if errors: raise SystemExit(1)

if __name__ == '__main__': main()
